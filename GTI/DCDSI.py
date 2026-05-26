import torch
import torch.nn as nn
import torch.nn.functional as F
class DynamicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, ratio=0.25, K=4, stride=1):
        super(DynamicConv, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.K = K
        self.stride = stride
        self.padding = kernel_size // 2
        reduce_planes = max(1, int(in_planes * ratio))
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_planes, reduce_planes, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduce_planes, K, 1, bias=False),
            nn.Softmax(dim=1)
        )
        self.weight = nn.Parameter(torch.empty(K, out_planes, in_planes, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(K, out_planes))
        nn.init.kaiming_uniform_(self.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        attn = self.attention(x)  # [B, K, 1, 1]
        attn = attn.view(B, self.K, 1, 1, 1, 1)
        weight = self.weight.unsqueeze(0)  # [1, K, out, in, k, k]
        fused_weight = (attn * weight).sum(dim=1)  # [B, out, in, k, k]
        bias = self.bias.unsqueeze(0)  # [1, K, out]
        attn_bias = attn.view(B, self.K, 1)  # [B, K, 1]
        fused_bias = (attn_bias * bias).sum(dim=1)  # [B, out]
        x_reshaped = x.reshape(1, -1, H, W)
        weight_reshaped = fused_weight.reshape(-1, self.in_planes, self.kernel_size, self.kernel_size)
        bias_reshaped = fused_bias.reshape(-1)
        output = F.conv2d(
            input=x_reshaped,
            weight=weight_reshaped,
            bias=bias_reshaped,
            stride=self.stride,
            padding=self.padding,
            groups=B
        )
        output = output.reshape(B, self.out_planes, H, W)
        return output
class DynamicConvBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.dconv = DynamicConv(in_planes, out_planes)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dconv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x
class ZPool(nn.Module):
    def forward(self, x):
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        return torch.cat([max_pool, avg_pool], dim=1)
class AttentionGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.zpool = ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.zpool(x)
        out = self.conv(out)
        return self.sigmoid(out)
class TripletAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.cw_gate = AttentionGate()
        self.hc_gate = AttentionGate()
        self.hw_gate = AttentionGate()

    def forward(self, x):
        # H-W维度注意力
        x_hw = x * self.hw_gate(x)

        # C-W维度注意力（绕H轴旋转）
        x_cw = x.permute(0, 2, 1, 3).contiguous()
        x_cw = x_cw * self.cw_gate(x_cw)
        x_cw = x_cw.permute(0, 2, 1, 3).contiguous()

        # H-C维度注意力（绕W轴旋转）
        x_hc = x.permute(0, 3, 2, 1).contiguous()
        x_hc = x_hc * self.hc_gate(x_hc)
        x_hc = x_hc.permute(0, 3, 2, 1).contiguous()

        # 融合三个分支
        return (x_hw + x_cw + x_hc)/ 3


# 完整网络
class DynamicNet(nn.Module):
    def __init__(self, in_planes):
        super().__init__()
        # 动态卷积层
        self.layers = nn.Sequential(
            DynamicConvBlock(in_planes, 128),
            DynamicConvBlock(128, 256),
            DynamicConvBlock(256, in_planes),
            #DynamicConvBlock(128, 96)
        )
        self.D1=DynamicConvBlock(in_planes, 32)
        self.D2=DynamicConvBlock(in_planes, 64)
        self.D3=DynamicConvBlock(in_planes, in_planes)

        # 三重注意力
        self.ta = TripletAttention()

        # 分类头
        self.pool = nn.AdaptiveAvgPool2d(1)
        #self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        #x = self.layers(x)
        x1 = self.D1(x)
        print(x1.shape) #(2,32,5,5)
        x2 = self.D2(x)
        print(x2.shape)#(2,64,5,5)
        x3 = self.D3(x)
        print(x3.shape)#(2,96,5,5)
        out = torch.zeros_like(x3)
        out[:, :32] += x1
        out[:, :64] += x2
        out += x3
        x = self.ta(out)
        return x


# 测试代码
if __name__ == '__main__':
    # 设备选择
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    x = torch.randn(2, 96, 5, 5).to(device)
    model = DynamicNet(96).to(device)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")