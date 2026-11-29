import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.d_model = d_model
    
    def forward(self, x, mask=None):
        B, L, _ = x.shape 

        Q = self.W_q(x) # B L d_model
        K = self.W_k(x) # B L d_model
        V = self.W_v(x)
        
        # B L L = B L d_model @ B d_model L
        scores = Q @ K.transpose(-1,-2) / self.d_model ** 0.5
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # B L L
        attn = torch.softmax(scores, dim=-1)
        
        out = attn @ V # B L L @ B L d_model = B L d_model
        return out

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
    
    def forward(self, x, mask=None):
        B, L, _ = x.shape 

        Q = self.W_q(x) # B L d_model
        K = self.W_k(x) # B L d_model
        V = self.W_v(x) 
        
        Q = Q.view(B, L, self.num_head, self.d_k).transpose(1,2) # B num_head L d_k
        K = K.view(B, L, self.num_head, self.d_k).transpose(1,2) 
        V = V.view(B, L, self.num_head, self.d_k).transpose(1,2)
        
        # B num_head L L = B num_head L d_k @ B num_head d_k L
        scores = Q @ K.transpose(-1,-2) / self.d_k ** 0.5
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # B num_head L L
        attn = torch.softmax(scores, dim=-1)
        
        out = attn @ V #B num_head L L @ B num_head L d_k = B num_head L d_k
        out = out.transpose(1,2).reshape(B, L, self.d_model)
        out = self.W_o(out)
        return out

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
        
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,self.kv_dim)
        self.W_v = nn.Linear(d_model,self.kv_dim)
        self.W_o = nn.Linear(d_model,d_model)

    def forward(self, x, mask=None):
        B, L, _ = x.shape 

        Q = self.W_q(x) # B L d_model
        K = self.W_k(x) # B L kv_dim
        V = self.W_v(x) # B L kv_dim
        
        Q = Q.view(B, L, self.num_head, self.d_k).transpose(1,2) # B num_head L d_k
        K = K.view(B, L, self.num_kv_head, self.d_k).transpose(1,2) # B kv_head L d_k
        V = V.view(B, L, self.num_kv_head, self.d_k).transpose(1,2) # B kv_head L d_k
        
        K = K.repeat_interleave(self.num_head // self.num_kv_head, dim = 1) # B num_head L d_k
        V = V.repeat_interleave(self.num_head // self.num_kv_head, dim = 1) # B num_head L d_k
        
        # B num_head L L = B num_head L d_k @ B num_head d_k L
        scores = Q @ K.transpose(-1,-2) / self.d_k ** 0.5
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # B num_head L L
        attn = torch.softmax(scores, dim=-1)
        
        out = attn @ V #B num_head L L @ B num_head L d_k = B num_head L d_k
        out = out.transpose(1,2).reshape(B, L, self.d_model)
        out = self.W_o(out)
        return out
    

if __name__ == "__main__":
    x = torch.randn(2,10,64)

    self_attention = Attention(64)
    mha = MHA(8,64)
    gqa = GQA(8,4,64)
    causal_mask = torch.tril(torch.ones(10,10))
    print(self_attention(x,causal_mask).shape)
    print(mha(x,causal_mask).shape)
    print(gqa(x,causal_mask).shape)
    print(GQA(8, 8, 64)(x, causal_mask).shape)   # 退化成 MHA
    print(GQA(8, 1, 64)(x, causal_mask).shape)   # 退化成 MQA
