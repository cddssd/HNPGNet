import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def get_freq_indices(method):
    assert method in ['top1','top2','top4','top8','top16','top32',
                      'bot1','bot2','bot4','bot8','bot16','bot32',
                      'low1','low2','low4','low8','low16','low32']#根据输入的频率选择方法，返回对应的 x/y 方向频率索引列表
    num_freq = int(method[3:])## 提取方法中的数字
    if 'top' in method: #根据不同方法选择预定义的索引列表，并截取前num_freq个    # 选择高频分量
        all_top_indices_x = [0,0,6,0,0,1,1,4,5,1,3,0,0,0,3,2,4,6,3,5,5,2,6,5,5,3,3,4,2,2,6,1]
        all_top_indices_y = [0,1,0,5,2,0,2,0,0,6,0,4,6,3,5,2,6,3,3,3,5,1,1,2,4,2,1,1,3,0,5,3]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
    elif 'low' in method:## 选择低频分量
        all_low_indices_x = [0,0,1,1,0,2,2,1,2,0,3,4,0,1,3,0,1,2,3,4,5,0,1,2,3,4,5,6,1,2,3,4]
        all_low_indices_y = [0,1,0,1,2,0,1,2,2,3,0,0,4,3,1,5,4,3,2,1,0,6,5,4,3,2,1,0,6,5,4,3]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    elif 'bot' in method:
        all_bot_indices_x = [6,1,3,3,2,4,1,2,4,4,5,1,4,6,2,5,6,1,6,2,2,4,3,3,5,5,6,2,5,5,3,6]
        all_bot_indices_y = [6,4,4,6,6,3,1,4,4,5,6,5,2,2,5,1,4,3,5,0,3,1,1,2,4,2,1,1,5,3,3,3]
        mapper_x = all_bot_indices_x[:num_freq]
        mapper_y = all_bot_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y



class FrequencyGraphConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(FrequencyGraphConv, self).__init__()
        self.register_parameter('adj',
                                nn.Parameter(torch.eye(in_channels) + torch.randn(in_channels, in_channels) * 0.01))
        self.conv = nn.Linear(in_channels, out_channels)

    def forward(self, x):
        adj = F.softmax(self.adj, dim=-1)
        support = torch.matmul(x, adj.t())
        return self.conv(support)


class GCNMultiSpectralAttention(nn.Module):
    def __init__(self, channel, dct_h, dct_w, reduction=16, freq_sel_method='top16'):
        super().__init__()
        self.dct_h = dct_h
        self.dct_w = dct_w

        mapper_x, mapper_y = get_freq_indices(freq_sel_method)
        self.num_freq = len(mapper_x)
        assert channel % self.num_freq == 0, "Channel must be divisible by num_freq"
        self.c_per_f = channel // self.num_freq

        # 1. 频率特征提取层 (DCT Weights)
        self.register_buffer('dct_weights', self._get_dct_kernel(dct_h, dct_w, mapper_x, mapper_y))

        # 2. 创新点：基于图卷积的交互层
        # 将 [N, Num_Freq, C_per_f] 映射并交互
        self.gcn_interact = nn.Sequential(
            FrequencyGraphConv(self.num_freq, self.num_freq),
            nn.LeakyReLU(0.2, inplace=True),
            FrequencyGraphConv(self.num_freq, self.num_freq)
        )

        # 3. 最终权重生成 (Excitation)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def _get_dct_kernel(self, h, w, mapper_x, mapper_y):
        n_freq = len(mapper_x)
        kernel = torch.zeros(n_freq, h, w)
        for i, (u, v) in enumerate(zip(mapper_x, mapper_y)):
            for y in range(h):
                for x in range(w):
                    coeff_x = 1 / math.sqrt(h) if u == 0 else math.sqrt(2 / h)
                    coeff_y = 1 / math.sqrt(w) if v == 0 else math.sqrt(2 / w)
                    kernel[i, y, x] = coeff_x * math.cos(math.pi * u * (y + 0.5) / h) * \
                                      coeff_y * math.cos(math.pi * v * (x + 0.5) / w)
        return kernel

    def forward(self, x):

        n, c, h, w = x.shape
        x_res = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w)) if (h, w) != (self.dct_h, self.dct_w) else x
        x_split = x_res.view(n, self.num_freq, self.c_per_f, self.dct_h, self.dct_w)
        spectral_node_features = torch.einsum('nfchw,fhw->nfc', x_split, self.dct_weights)
        spec_trans = spectral_node_features.transpose(1, 2)
        interacted_features = self.gcn_interact(spec_trans)
        z = interacted_features.transpose(1, 2).reshape(n, c)
        y = self.fc(z).view(n, c, 1, 1)

        return x * y.expand_as(x)
if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    input1 = torch.randn(2, 96, 5,5).to(device)
    model=GCNMultiSpectralAttention(96,dct_h=16, dct_w=16, freq_sel_method='top16').to(device)
    output = model(input1)
    print(output.shape)


