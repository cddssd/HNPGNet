import torch
import torch.nn as nn
import torch.nn.functional as F
from HSS import *
import math
class KANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, grid_size=5, spline_order=3):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.num_basis = grid_size + spline_order
        grid = torch.linspace(-1, 1, grid_size + 1)
        self.register_buffer("grid", grid)
        self.spline_weight = nn.Parameter(torch.empty(input_dim, output_dim, self.num_basis))
        nn.init.kaiming_uniform_(self.spline_weight, a=0.1)  # 🔥 更稳定
        self.mu_a = nn.Parameter(torch.full((input_dim, output_dim), 0.1))
        self.mu_b = nn.Parameter(torch.full((input_dim, output_dim), 0.1))

    def b_spline(self, x):
        x = x.unsqueeze(-1)
        grid = self.grid
        h = grid[1] - grid[0]

        # 扩展边界网格
        left_pads = torch.arange(-self.spline_order, 0, device=x.device) * h + grid[0]
        right_pads = torch.arange(1, self.spline_order + 1, device=x.device) * h + grid[-1]
        full_grid = torch.cat([left_pads, grid, right_pads])
        bases = ((x >= full_grid[:-1]) & (x < full_grid[1:])).float()
        for k in range(1, self.spline_order + 1):
            left_den = full_grid[k:-1] - full_grid[:-(k + 1)]
            right_den = full_grid[k + 1:] - full_grid[1:-k]

            term1 = (x - full_grid[:-(k + 1)]) / (left_den + 1e-8)
            term2 = (full_grid[k + 1:] - x) / (right_den + 1e-8)
            bases = term1 * bases[:, :, :-1] + term2 * bases[:, :, 1:]

        return bases[:, :, :self.num_basis]

    def forward(self, x):
        B = self.b_spline(x)
        spline = torch.einsum("bin,ion->bio", B, self.spline_weight)
        silu = F.silu(x).unsqueeze(-1)
        edge_out = self.mu_a * silu + self.mu_b * spline
        out = edge_out.sum(dim=1) / torch.sqrt(torch.tensor(self.input_dim, device=x.device))
        return out
class DeepKAN3Layers(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=32, out_dim=2):
        super().__init__()
        self.layer1 = KANLayer(input_dim=in_dim, output_dim=hidden_dim)
        self.layer2 = KANLayer(input_dim=hidden_dim, output_dim=hidden_dim)
        self.layer3 = KANLayer(input_dim=hidden_dim, output_dim=out_dim)

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        return x3
class KANSpectralAnalyzer(nn.Module):
    def __init__(self, grid_size=5, spline_order=3):
        super(KANSpectralAnalyzer, self).__init__()
        self.kan_core = DeepKAN3Layers(in_dim=2, hidden_dim=10, out_dim=2)
        self.smilt=compute_hypersphere_similarity

    def compute_normalized_spectral_angles(self, tensor1, tensor2):
        cosine_similarity=self.smilt(tensor1, tensor2)
        logits = self.kan_core(cosine_similarity)
        return torch.softmax(logits, dim=1)
if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    t1 = torch.randn(2, 166).to(device)
    t2 = torch.randn(2, 166).to(device)
    x = torch.randn(2, 2, requires_grad=True).to(device)
    analyzer = KANSpectralAnalyzer().to(device)
    probs = analyzer.compute_normalized_spectral_angles(t1, t2)
    print("Probabilities Shape:", probs.shape)