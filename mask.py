import torch
import torch.nn.functional as F

import attention

B, L, d_model = 2, 10, 64

# 1. causal mask: query i can only see keys j <= i
i = torch.arange(L)[:, None]   # L 1
j = torch.arange(L)[None, :]   # 1 L
causal = j <= i                # L L, True = can attend

# 2. padding mask: key positions >= length are padding
length = torch.tensor([6, 4])                         # B
pad = torch.arange(L)[None, :] < length[:, None]      # B L
pad_mask = pad[:, None, None, :]                      # B 1 1 L, masks keys only

# 3. combined: B 1 L L, broadcasts over heads
mask = pad_mask & causal[None, None, :, :]


# 测试
print(torch.equal(causal, torch.tril(torch.ones(L, L)).bool()))   # True
print(mask.shape)          # B 1 L L
print(mask[1, 0].int())    # length=4: lower-triangular, cols 4.. all 0

x = torch.randn(B, L, d_model)

# single head: scores are B L L, so drop the head dim -> mask[:, 0] is B L L
self_attention = attention.Attention(d_model)
out = self_attention(x, mask[:, 0])
Q, K, V = self_attention.W_q(x), self_attention.W_k(x), self_attention.W_v(x)
ref = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask[:, 0])
print(torch.allclose(out, ref, atol=1e-5))   # True

# multi-head: B 1 L L broadcasts to B H L L
mha = attention.MHA(8, d_model)
gqa = attention.GQA(8, 4, d_model)
print(mha(x, mask).shape)
print(gqa(x, mask).shape)
print(attention.GQA(8, 8, d_model)(x, mask).shape)   # 退化成 MHA
print(attention.GQA(8, 1, d_model)(x, mask).shape)   # 退化成 MQA

# causal check: changing future tokens must not change earlier outputs
x2 = x.clone()
x2[:, 3:] = torch.randn(B, L - 3, d_model)
print(torch.allclose(mha(x, mask)[:, :3], mha(x2, mask)[:, :3], atol=1e-6))   # True
