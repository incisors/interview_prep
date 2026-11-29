import torch


def softmax(x, dim=-1):
    # 减 max: 分子分母同乘 exp(-max), 结果不变, 但 exp 不会溢出
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)                                   # -inf -> 0, mask 自然生效
    return e / e.sum(dim=dim, keepdim=True)

def softmax(x, dim = -1):
    x = x - x.max(dim=dim, keepdim = True).values
    e = torch.exp(x)
    return e/e.sum(dim=dim, keepdim=True)

x = torch.randn(2,10,10)
print(torch.allclose(softmax(x), torch.softmax(x,dim=-1)))


# 测试
x = torch.randn(2, 10, 10)
print(torch.allclose(softmax(x), torch.softmax(x, dim=-1)))  # True

x = torch.tensor([1000.0, 1001.0, 1002.0])                  # 不减 max 会 nan
print(softmax(x))  # tensor([0.0900, 0.2447, 0.6652])
