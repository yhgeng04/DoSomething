import torch.nn as nn
from torch.nn import functional as F
import math
import torch

class CasualSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_embed = config.num_embed
        self.num_head = config.num_head
        assert self.num_embed % self.num_head == 0
        self.dropout = config.dropout
        self.fn_dropout = nn.Dropout(self.dropout)
        self.fn_linear = nn.Linear(self.num_embed, self.num_embed)
        # attention mask
        self.register_buffer('attn_mask', torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))
    def forward(self, x):
        B, T, C = x.size()
        Q, K, V = self.fn_linear(x), self.fn_linear(x), self.fn_linear(x)

        # reshape according to Multi Head Attention
        # former shape(B, T, H, HS) to (B, H, T, HS) for better parallel
        Q = Q.view(B, T, self.num_head, self.num_embed // self.num_head).transpose(1, 2)
        K = K.view(B, T, self.num_head, self.num_embed // self.num_head).transpose(1, 2)
        V = V.view(B, T, self.num_head, self.num_embed // self.num_head).transpose(1, 2)

        # Self Attention
        # attn shape(B, H, T, T)
        attn = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
        attn = attn.masked_fill(self.attn_mask[:, :, :T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.fn_dropout(attn)
        y = attn @ V
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.fn_dropout(self.fn_linear(y))
        return y

