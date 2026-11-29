import torch
import torch.nn as nn
import torch.nn.functional as F

def masked_max(x, m):                       # x: (B, N, n, d)   m: (B, N, n) bool
    x = x.masked_fill(~m[..., None], float("-inf"))
    out = x.max(dim=-2).values              # (B, N, d)
    return out.masked_fill(~m.any(-1)[..., None], 0.0)    # tokens with no real vector -> 0 (the token mask hides them)

import math
# -- $ relative descriptor between agents --
def wrap_angle(angles): return torch.atan2(torch.sin(angles), torch.cos(angles))

def ata_desc(pos, hed):
    dp = (pos.unsqueeze(1) - pos.unsqueeze(2)).permute(0, 1, 3, 2, 4)
    dx, dy = dp[..., 0], dp[..., 1]
    dist = torch.linalg.vector_norm(dp, dim=-1)
    rd = wrap_angle(torch.atan2(dy, dx) - hed.unsqueeze(-1))        # FIX: wrap
    dh = wrap_angle((hed.unsqueeze(1) - hed.unsqueeze(2)).permute(0, 1, 3, 2))   # FIX: wrap
    return torch.stack([dist, rd, dh.expand(rd.shape)], dim=-1)

# -- $ Embedding --
class FourierEmbedding(nn.Module):
    def __init__(self, k, dim, idim):
        super().__init__()
        self.freq_val, self.k = nn.parameter.Parameter(torch.randn(idim, k), True), k
        self.mdl_list = nn.ModuleList([
            nn.Sequential(nn.Linear((k*2)+1, dim) , nn.LayerNorm(dim), nn.ReLU(),
             nn.Linear(dim, dim)) for _ in range(idim)])
        self.norm, self.relu, self.fc = nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim)
    def forward(self, x):
        x = x.unsqueeze(-1)
        zx = 2*torch.pi*x*self.freq_val
        fcos,fsin = torch.cos(zx), torch.sin(zx)
        cx = torch.concat([fcos, fsin, x], dim=-1)
        cx = torch.stack(
        [layer(cx[..., i, :]) for i, layer in enumerate(self.mdl_list)],dim=-1)
        out = self.fc(self.relu(self.norm(torch.sum(cx, dim=-1))))
        return out

# -- $ agent <-> agent attention --
def masked_softmax(scores, mask, dim):
    """scores [..., H]; mask [...] bool (True = attend). Fully masked rows give all-zero attention, no NaN."""
    if mask is None:
        return F.softmax(scores, dim=dim)
    m = mask.unsqueeze(-1)
    attn = F.softmax(scores.masked_fill(~m, torch.finfo(scores.dtype).min), dim=dim)
    return attn * m

class AgentAttention(nn.Module):
    def __init__(self, dim, nhead):
            super().__init__()
            self.nhead = nhead
            self.query_layer, self.key_layer = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.relkey_layer, self.relvalue_layer = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.value_layer, self.fc_output = nn.Linear(dim, dim), nn.Linear(dim, dim)   

    def forward(self, x, rel_emb, mask=None):
        # x [B,A,T,D]; rel_emb [B,A,T,M,D] (already embedded); mask [B,A,T,M]
        B, A, T, D = x.shape; M = rel_emb.shape[3]; H = self.nhead; dh = D // H
        q = self.query_layer(x).view(B, A, T, H, dh)
        k = self.key_layer(x).view(B, A, T, H, dh)
        v = self.value_layer(x).view(B, A, T, H, dh)
        rk = self.relkey_layer(rel_emb).view(B, A, T, M, H, dh)
        rv = self.relvalue_layer(rel_emb).view(B, A, T, M, H, dh)
        s = torch.einsum('bithd,bjthd->bitjh', q, k) + (q.unsqueeze(3) * rk).sum(-1)
        attn = masked_softmax(s / dh ** 0.5, mask, dim=3)
        out = torch.einsum('bitjh,bjthd->bithd', attn, v) + (attn.unsqueeze(-1) * rv).sum(3)
        return self.fc_output(out.reshape(B, A, T, D))

# class AgentAttentionBlock(nn.Module):.
 
# -- $ masked attention block --
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.q_layer = nn.Linear(dim, dim)
        self.k_layer = nn.Linear(dim, dim)
        self.v_layer = nn.Linear(dim, dim)
        self.outhead = nn.Linear(dim, dim)

    def forward(self, x, mask, bias=None):
        B, HW, C = x.shape
        Q, K, V = self.q_layer(x), self.k_layer(x), self.v_layer(x)
        head_dim = (B, HW, self.n_heads, C//self.n_heads)
        Q_head, K_head, V_head = Q.view(head_dim), K.view(head_dim), V.view(head_dim) # (B, HW, n_heads, dim/nheads)
        permuted_seq = (0, 2, 1, 3)
        Q_head, K_head, V_head = Q_head.permute(permuted_seq), K_head.permute(permuted_seq), V_head.permute(permuted_seq) # (B, n_heads, HW, dim/nheads)
        attn_scores = (Q_head @ K_head.transpose(-2, -1)) / (C // self.n_heads) ** 0.5   # (B, n_heads, HW, HW)
        if bias is not None: attn_scores = attn_scores + bias
        attn_scores = attn_scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)                                   # (B, n_heads, HW, softmax(HW))
        attn_out = attn_weights @ V_head                                            # ((B, n_heads, HW, 32))
        output = attn_out.permute(0, 2, 1, 3).contiguous().view(B, HW, C)
        assert output.shape == (B, HW, C)
        return self.outhead(output)

class RelBias(nn.Module):
    def __init__(self, heads, layers, k=16, dim=32):
        super().__init__()
        self.four = FourierEmbedding(k, dim, idim=3)               # your module
        self.heads = nn.ModuleList(nn.Linear(dim, heads) for _ in range(layers))

    def forward(self, pos, hed, n_total):                          # pos [B,A,2], hed [B,A] (last observed step)
        A = pos.shape[1]
        desc = ata_desc(pos[:, :, None], hed[:, :, None]).squeeze(2)    # T=1 -> [B,A,A,3]
        desc = torch.stack([desc[..., 0] / 50, desc[..., 1] / math.pi, desc[..., 2] / math.pi], -1)
        z = self.four(desc)                                             # [B,A,A,dim]
        pad = n_total - A
        return [F.pad(h(z).permute(0, 3, 1, 2), (0, pad, 0, pad)) for h in self.heads]   # layers x [B,H,N,N]

    

class AttnBlock(nn.Module):
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.multihead_attn = MultiHeadAttention(dim=d, n_heads=heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, bias=None):
        x = x + self.multihead_attn(self.norm1(x), mask, bias)
        x = x + self.ffn(self.norm2(x))
        return x * mask[..., None]
        

class SceneModel(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, T=60, num_paths=6,
             use_agents=True, use_lanes=True, use_relbias=False, use_aa=False):
        super().__init__()
        self.T, self.K, self.use_aa, self.rel = T, num_paths, use_aa, use_relbias
        self.use_agents, self.use_lanes = use_agents, use_lanes
        self.rel = RelBias(heads, layers) if use_relbias else None
        if use_aa:
            self.fourier = FourierEmbedding(16, d, 3)
            self.aa_norm, self.aa = nn.LayerNorm(d), AgentAttention(d, heads)
        self.agent_mlp = nn.Sequential(nn.Linear(7, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.lane_mlp  = nn.Sequential(nn.Linear(5, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.type_emb  = nn.Embedding(10, d)
        self.blocks    = nn.ModuleList([AttnBlock(d, heads) for _ in range(layers)])
        self.norm      = nn.LayerNorm(d)
        self.traj_head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, T * num_paths * 2))
        self.prob_head = nn.Linear(d, num_paths)
        nn.init.normal_(self.traj_head[-1].weight, std=1e-3)    # small RANDOM, so the modes differ
        nn.init.zeros_(self.traj_head[-1].bias)
        self.register_buffer("t", torch.arange(1, T + 1).float() * 0.1)

    def forward(self, b):
        B = b["v49"].shape[0]
        a = masked_max(self.agent_mlp(b["agents"]), b["agent_m"]) + self.type_emb(b["agent_t"])
        if self.use_aa and self.use_agents:                         # AA block, right after `a`
            ag1 = b["agents"][:, :, -1:]
            desc = ata_desc(ag1[..., 0:2], ag1[..., 6])
            desc = desc / torch.tensor([50., math.pi, math.pi], device=desc.device)
            t = b["agent_tok"]
            m = t[:, :, None, None] & t[:, None, None, :]
            a = a + self.aa(self.aa_norm(a).unsqueeze(2), self.fourier(desc), m).squeeze(2)
        l = masked_max(self.lane_mlp(b["lanes"]), b["lane_m"])
        a_ok = b["agent_tok"] & (self.use_agents or torch.arange(a.shape[1], device=a.device) == 0)
        l_ok = b["lane_tok"] & self.use_lanes
        x, ok = torch.cat([a, l], 1), torch.cat([a_ok, l_ok], 1)
        ag = b["agents"][:, :, -1]
        if self.rel is not None and self.use_agents: biases = self.rel(ag[..., 0:2], ag[..., 6], x.shape[1])
        else: biases = [None] * len(self.blocks)
        for blk, bias in zip(self.blocks, biases):
            x = blk(x, ok, bias)
        h = self.norm(x[:, 0])
        base = self.t[None, :, None] * b["v49"][:, None, :]                       # (B, T, 2)
        trajs = base[:, None] + self.traj_head(h).view(B, self.K, self.T, 2)     # (B, K, T, 2)
        return trajs, self.prob_head(h), base
    
if __name__ == '__main__':pass
