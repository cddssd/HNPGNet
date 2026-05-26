import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleWKANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        grid = torch.linspace(-1, 1, grid_size + 2 * spline_order + 1)
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.1
        )
        self.spline_weight = nn.Parameter(
            torch.randn(1, in_features, grid_size + spline_order) * 0.1
        )
        self.spline_scaler = nn.Parameter(
            torch.randn(out_features, in_features) * 0.1
        )

    def b_splines(self, x):
        x = x.unsqueeze(-1)
        grid = self.grid

        # 0 阶 B 样条基函数
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)

        # Cox-de Boor 递归
        for k in range(1, self.spline_order + 1):
            left_denominator = grid[:, k:-1] - grid[:, :-(k + 1)]
            right_denominator = grid[:, k + 1:] - grid[:, 1:(-k)]

            left_denominator = left_denominator + 1e-8
            right_denominator = right_denominator + 1e-8

            left = (
                (x - grid[:, :-(k + 1)])
                / left_denominator
                * bases[:, :, :-1]
            )

            right = (
                (grid[:, k + 1:] - x)
                / right_denominator
                * bases[:, :, 1:]
            )

            bases = left + right

        return bases

    def forward(self, x):
        base_output = F.linear(F.silu(x), self.base_weight)

        # 路径 B：样条分支
        spline_bases = self.b_splines(x)

        # [B, in_features, coeff] -> [B, in_features]
        spline_features = (spline_bases * self.spline_weight).sum(dim=-1)

        # [B, in_features] -> [B, out_features]
        spline_output = F.linear(spline_features, self.spline_scaler)

        return base_output + spline_output

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()

        p = l1_fake / (regularization_loss_activation + 1e-8)
        regularization_loss_entropy = -torch.sum(p * torch.log(p + 1e-8))

        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


class ThreeLayerWKAN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim1,
        hidden_dim2,
        output_dim,
        grid_size=5,
        spline_order=3,
        dropout=0.0
    ):
        super().__init__()

        self.layer1 = SimpleWKANLinear(
            in_features=input_dim,
            out_features=hidden_dim1,
            grid_size=grid_size,
            spline_order=spline_order
        )

        self.layer2 = SimpleWKANLinear(
            in_features=hidden_dim1,
            out_features=hidden_dim2,
            grid_size=grid_size,
            spline_order=spline_order
        )

        self.layer3 = SimpleWKANLinear(
            in_features=hidden_dim2,
            out_features=output_dim,
            grid_size=grid_size,
            spline_order=spline_order
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 第一层 WKAN
        x = self.layer1(x)
        x = F.silu(x)
        x = self.dropout(x)

        # 第二层 WKAN
        x = self.layer2(x)
        x = F.silu(x)
        x = self.dropout(x)

        # 第三层 WKAN
        x = self.layer3(x)

        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        reg_loss = 0.0

        reg_loss += self.layer1.regularization_loss(
            regularize_activation,
            regularize_entropy
        )

        reg_loss += self.layer2.regularization_loss(
            regularize_activation,
            regularize_entropy
        )

        reg_loss += self.layer3.regularization_loss(
            regularize_activation,
            regularize_entropy
        )
        return reg_loss
if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = ThreeLayerWKAN( input_dim=4,
        hidden_dim1=10,
        hidden_dim2=10,
        output_dim=2,
        grid_size=5,
        spline_order=3,
        dropout=0.0).to(device)
    x = torch.randn(3, 4, requires_grad=True).to(device)
    output = model(x)
    print(output.shape)