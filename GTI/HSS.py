import torch
import math

##Hypersphere Similarity Space
def compute_hypersphere_similarity(tensor1, tensor2):
    norms1 = torch.norm(tensor1, dim=1, keepdim=True)
    norms2 = torch.norm(tensor2, dim=1, keepdim=True)

    x = tensor1 / (norms1 + 1e-8)
    y = tensor2 / (norms2 + 1e-8)
    cos = torch.sum(x * y, dim=1, keepdim=True)
    cos = torch.clamp(cos, -1.0, 1.0)
    cos2 = cos ** 2   # 更稳定 + 去符号
    euclidean_dist = torch.norm(x - y, dim=1, keepdim=True)
    dist_norm = euclidean_dist / math.sqrt(2)
    similarity = cos2 * (1 - dist_norm)
    similarity = torch.clamp(similarity, 0.0, 1.0)
    difference = 1 - similarity

    probabilities = torch.cat([difference, similarity], dim=1)

    return probabilities