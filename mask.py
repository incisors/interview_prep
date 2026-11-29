
import torch
import torch.nn as nn

import attention


causal_mask = torch.tril(torch.ones(10,10))

L = 5
i = torch.arange(L)[:, None]
j = torch.arange(L)[None, :]

causal = j <= i

print(L)
print(i)
print(j)
print(causal)


x = torch.randn(2,10,64)

self_attention = attention.Attention(64)
mha = attention.MHA(8,64)
gqa = attention.GQA(8,4,64)


print(self_attention(x,causal_mask).shape)
print(mha(x,causal_mask).shape)
print(gqa(x,causal_mask).shape)
print(attention.GQA(8, 8, 64)(x, causal_mask).shape)   # 退化成 MHA
print(attention.GQA(8, 1, 64)(x, causal_mask).shape)   # 退化成 MQA

