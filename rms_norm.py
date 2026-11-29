import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim = -1, keepdim = True) + self.eps)
        return x / rms * self.weight
        

# 测试
norm = RMSNorm(d_model=512)
x = torch.randn(2, 10, 512)
print(norm(x).shape)  # torch.Size([2, 10, 512])

ref = nn.RMSNorm(512, eps=1e-6)
print(torch.allclose(norm(x), ref(x), atol=1e-6))  # True


rms_norm = nn.RMSNorm(512,eps = 1e-6)
print(torch.allclose(rms_norm(x), norm(x)))
