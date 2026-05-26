from WCPEM import *
from FGIA import *
from DCDSI import *
import torch
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from LKAN import *
class SwishImplementation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_tensors[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))
class MemoryEfficientSwish(nn.Module):
    def forward(self, x):
        return SwishImplementation.apply(x)
class PatchEmbed(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()

        if downsample:
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 2, 1),
                nn.GELU(),
                nn.BatchNorm2d(out_channels),

                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                nn.GELU(),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 1, 1),
                nn.GELU(),
                nn.BatchNorm2d(out_channels),

                nn.Conv2d(out_channels, out_channels, 1, 1, 0),
                nn.GELU(),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        x = self.proj(x)
        return x
class PatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        x = self.proj(x)
        return x
class HNPGNet(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000,
                 embed_dim=[96, 192, 384, 768], depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 n_iter=[1, 1, 1, 1], stoken_size=[8, 4, 2, 1],
                 mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 projection=None, freeze_bn=False,
                 layerscale=[False, False, False, False], init_values=1e-6, temperature=0.5, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.num_features = embed_dim[0]
        self.mlp_ratio = mlp_ratio
        self.freeze_bn = freeze_bn
        self.temperature = temperature

        self.patch_embed = PatchEmbed(in_chans, embed_dim[0])
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.lkan= ThreeLayerWKAN(input_dim=2,hidden_dim1=32,hidden_dim2=32,output_dim=2, grid_size=5, spline_order=3,dropout=0.0)
        #16 16, 16 ,32
        self.kansp=KANSpectralAnalyzer()
        self.f_prob = nn.ModuleList()
        self.f_prob.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(embed_dim[0], num_classes - 1),
            nn.Softmax(dim=1)
        ))

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        self.proj = nn.Conv2d(self.num_features, projection, 1) if projection else None
        self.norm = nn.BatchNorm2d(projection)
        self.swish = MemoryEfficientSwish()
        self.f_prob.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(projection, num_classes - 1),
            nn.Softmax(dim=1)
        ))
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.f_prob.append(nn.Sequential(
            nn.Flatten(),
            nn.Linear(2400, num_classes - 1),#2400
            nn.Softmax(dim=1)
        ))
        self.f_prob.append(nn.Sequential(
            nn.Flatten(),
            nn.Linear(2400, num_classes - 1),  # 2400
            nn.Softmax(dim=1)
        ))
        self.f_prob.append(nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, num_classes - 1),  # 2400
            nn.Softmax(dim=1)
        ))
        self.head = nn.Linear(projection or self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)
        self.bgcdn=GCNMultiSpectralAttention(96,dct_h=16, dct_w=16, freq_sel_method='top16')
        self.at= DynamicNet(96)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def get_center_values(self, batch_tensor):
        _, _, p, _ = batch_tensor.shape
        center_idx = p // 2
        center_values = batch_tensor[:, :, center_idx, center_idx]
        return center_values

    def compute_normalized_spectral_angles(self, tensor1, tensor2):
        norms1 = torch.norm(tensor1, dim=1, keepdim=True)
        norms2 = torch.norm(tensor2, dim=1, keepdim=True)
        normalized_tensor1 = tensor1 / (norms1 + 1e-8)
        normalized_tensor2 = tensor2 / (norms2 + 1e-8)
        cosine_similarity = torch.sum(normalized_tensor1 * normalized_tensor2, dim=1, keepdim=True)
        spectral_angles = torch.acos(torch.clamp(cosine_similarity, -1.0, 1.0))
        difference_probability = spectral_angles / torch.pi
        similarity_probability = 1 - difference_probability
        probabilities = torch.cat([difference_probability, similarity_probability], dim=1)

        return probabilities

    def compute_posterior(self, prior_probs, likelihood_probs):
        unnormalized_posterior = prior_probs * likelihood_probs
        evidence = unnormalized_posterior.sum(dim=1, keepdim=True)
        posterior_probs = unnormalized_posterior / evidence
        return posterior_probs

    def forward(self, x1, x2):
        x1 = x1.permute(0, 3, 1, 2)
        x2 = x2.permute(0, 3, 1, 2)
        bayesian_prob_step = 0
        f_prob_likelyhood_list = []
        f_prob_posterior_list = []
        f = []
        x1_center = self.get_center_values(x1)
        x2_center = self.get_center_values(x2)
        #print("center:", x1_center.shape)
        sam_prob = self.kansp.compute_normalized_spectral_angles(x1_center, x2_center)
        f_prob_likelyhood = sam_prob
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = sam_prob
        f_prob_posterior_list.append(f_prob_posterior)
        x1 = self.patch_embed(x1)
        x2 = self.patch_embed(x2)
        #print("patch embedding:", x1.shape)
        x1 = self.pos_drop(x1)
        x2 = self.pos_drop(x2)
        # print("patch dropout:", x1.shape)
        f.append(x1 + x2)
        f_prob_likelyhood = self.f_prob[bayesian_prob_step](x1 + x2)
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = self.compute_posterior(f_prob_posterior, f_prob_likelyhood)
        f_prob_posterior_list.append(f_prob_posterior)
        bayesian_prob_step = bayesian_prob_step + 1
        xsp1= self.at(x1)
        xsp2= self.at(x2)
        xS1= self.bgcdn(x1)
        xS2= self.bgcdn(x2)
        x1=xsp1+xS1
        x2=xsp2+xS2
        f.append(x1 + x2)
        f_prob_likelyhood = self.f_prob[bayesian_prob_step](x1 + x2)
        f_prob_likelyhood = self.lkan(f_prob_likelyhood)
        #print(f_prob_likelyhood.shape)
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = self.compute_posterior(f_prob_posterior, f_prob_likelyhood)
        f_prob_posterior_list.append(f_prob_posterior)
        bayesian_prob_step = bayesian_prob_step + 1
        xsp1 = self.at(x1)
        xsp2 = self.at(x2)
        xS1 = self.bgcdn(x1)
        xS2 = self.bgcdn(x2)
        x1 = xsp1 + xS1
        x2 = xsp2 + xS2
        print(x2.shape)
        f.append(x1 + x2)
        f_prob_likelyhood = self.f_prob[bayesian_prob_step](x1 + x2)
        f_prob_likelyhood = self.lkan(f_prob_likelyhood)
        print(f_prob_likelyhood.shape)
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = self.compute_posterior(f_prob_posterior, f_prob_likelyhood)
        f_prob_posterior_list.append(f_prob_posterior)
        bayesian_prob_step = bayesian_prob_step + 1
        #print("project:", x1.shape)
        x1 = self.proj(x1)
        x2 = self.proj(x2)
        x1 = self.norm(x1)
        x2 = self.norm(x2)
        x1 = self.swish(x1)
        x2 = self.swish(x2)
        f.append(x1 + x2)
        f_prob_likelyhood = self.f_prob[bayesian_prob_step](x1 + x2)
        f_prob_likelyhood = self.lkan(f_prob_likelyhood)
        #print(f_prob_likelyhood.shape)
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = self.compute_posterior(f_prob_posterior, f_prob_likelyhood)
        f_prob_posterior_list.append(f_prob_posterior)
        bayesian_prob_step = bayesian_prob_step + 1
        x1 = self.avgpool(x1).flatten(1)  # B C 1
        x2 = self.avgpool(x2).flatten(1)
        f.append(x1 + x2)
        f_prob_likelyhood = self.f_prob[bayesian_prob_step](x1 + x2)
        f_prob_likelyhood = self.lkan(f_prob_likelyhood)
        f_prob_likelyhood_list.append(f_prob_likelyhood)
        f_prob_posterior = self.compute_posterior(f_prob_posterior, f_prob_likelyhood)
        f_prob_posterior_list.append(f_prob_posterior)
        x = self.head(x1 + x2)
        x_sub = x[:, 1:]
        x_posterior = x_sub * f_prob_posterior / self.temperature
        x = torch.cat((x[:, :1], x_posterior), dim=1)
        #print("output:", x.shape)
        return x
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params
if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = HNPGNet(in_chans=155, num_classes=3, embed_dim=[96, 192], depths=[2, 2], num_heads=[3, 6], n_iter=[1, 1],
                    stoken_size=[2, 1], mlp_ratio=4., qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                    drop_path_rate=0.1, projection=96, freeze_bn=False, layerscale=[False, False, False, False],
                    init_values=1e-6).to(device)
    input1 = torch.randn(2, 5, 5, 155).to(device)
    input2 = torch.randn(2, 5, 5, 155).to(device)
    print("input1:",input1.shape,"input2:",input2.shape)
    output = model(input1, input2)
    print("output",output.shape)
