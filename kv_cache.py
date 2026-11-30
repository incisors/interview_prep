import torch
import torch.nn as nn

import mask

class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.d_model = d_model
    
    def forward(self, x, kv_cache=None): 
        B, L, _ = x.shape 

        Q = self.W_q(x) # B L d_model
        K = self.W_k(x) # B L d_model
        V = self.W_v(x) # B L d_model
        
        if kv_cache is not None:
            K_prev, V_prev = kv_cache
            K = torch.cat([K_prev, K], dim=1) # B L_total d_model
            V = torch.cat([V_prev, V], dim=1)
        new_cache = (K, V)
        
        L_total = K.shape[1]
        L_past = L_total - L
        
        # B L L_total = B L d_model @ B d_model L_total
        scores = Q @ K.transpose(-1,-2) / self.d_model ** 0.5
        
        mask = torch.tril(torch.ones(L, L_total, device=x.device), diagonal=L_past) 
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # B L L_total
        attn = torch.softmax(scores, dim=-1)

        out = attn @ V # B L L_total @ B L_total d_model = B L d_model
        return out, new_cache

class MHA(nn.Module):
    def __init__(self, num_head, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.W_o = nn.Linear(d_model,d_model)
        self.d_model = d_model
        self.num_head = num_head
        self.d_k = d_model // num_head
    
    def forward(self, x, kv_cache=None):
        B, L, _ = x.shape 

        Q = self.W_q(x) # B L d_model
        K = self.W_k(x) # B L d_model
        V = self.W_v(x) 
        
        Q = Q.view(B, L, self.num_head, self.d_k).transpose(1,2) # B num_head L d_k
        K = K.view(B, L, self.num_head, self.d_k).transpose(1,2) 
        V = V.view(B, L, self.num_head, self.d_k).transpose(1,2)
        
        if kv_cache is not None:
            K_prev, V_prev = kv_cache
            K = torch.cat([K_prev, K], dim=2) # B num_head L_total d_k
            V = torch.cat([V_prev, V], dim=2)
        new_cache = (K, V)
        
        L_total = K.shape[2]
        L_past = L_total - L
        
        # B num_head L L_total = B num_head L d_k @ B num_head d_k L_total
        scores = Q @ K.transpose(-1,-2) / self.d_k ** 0.5

        mask = torch.tril(torch.ones(L, L_total, device=x.device), diagonal=L_past)
        scores = scores.masked_fill(mask == 0, float('-inf'))

        # B num_head L L_total
        attn = torch.softmax(scores, dim=-1)

        out = attn @ V #B num_head L L_total @ B num_head L_total d_k = B num_head L d_k
        out = out.transpose(1,2).reshape(B, L, self.d_model)
        out = self.W_o(out)
        return out, new_cache
    
class GQA(nn.Module):
    def __init__(self, num_head, num_kv_head, d_model):
        super().__init__()
        assert d_model % num_head == 0
        assert num_head % num_kv_head == 0

        self.d_model = d_model
        self.num_head = num_head
        self.num_kv_head = num_kv_head
        self.d_k = d_model // num_head
        self.kv_dim = num_kv_head * self.d_k

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, self.kv_dim)
        self.W_v = nn.Linear(d_model, self.kv_dim)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, kv_cache=None):
        B, L_new, _ = x.shape

        Q = self.W_q(x)  # B L_new d_model
        K = self.W_k(x)  # B L_new kv_dim
        V = self.W_v(x)  # B L_new kv_dim

        Q = Q.view(B, L_new, self.num_head, self.d_k).transpose(1, 2)     # B H L_new d_k
        K = K.view(B, L_new, self.num_kv_head, self.d_k).transpose(1, 2)  # B kv_head L_new d_k
        V = V.view(B, L_new, self.num_kv_head, self.d_k).transpose(1, 2)  # B kv_head L_new d_k

        # 拼上历史的 K V
        if kv_cache is not None:
            K_past, V_past = kv_cache
            K = torch.cat([K_past, K], dim=2)  # B kv_head L_total d_k
            V = torch.cat([V_past, V], dim=2)
        new_cache = (K, V)  # ★ 存 repeat 之前的，只有 kv_head 份

        L_total = K.shape[2]
        L_past = L_total - L_new

        # repeat 只是为了算 attention，用完就丢
        rep = self.num_head // self.num_kv_head
        K = K.repeat_interleave(rep, dim=1)  # B H L_total d_k
        V = V.repeat_interleave(rep, dim=1)  # B H L_total d_k

        # B H L_new L_total
        scores = Q @ K.transpose(-1, -2) / self.d_k ** 0.5

        mask = torch.tril(torch.ones(L_new, L_total, device=x.device), diagonal=L_past)
        scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ V  # B H L_new d_k
        out = out.transpose(1, 2).reshape(B, L_new, self.d_model)
        out = self.W_o(out)
        return out, new_cache

if __name__ == "__main__":
    x = torch.randn(2,10,64)

    self_attention = Attention(64)
    mha = MHA(8,64)
    gqa = GQA(8,4,64)
    x_new = torch.randn(2,1,64)
    for name, m in [("attn", self_attention), ("mha", mha), ("gqa", gqa),
                    ("gqa->mha", GQA(8, 8, 64)), ("gqa->mqa", GQA(8, 1, 64))]:
        out, cache = m(x)               # prefill
        out, cache = m(x_new, cache)    # decode 1 token
        print(name, out.shape, cache[0].shape)
