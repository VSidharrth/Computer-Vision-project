"""
Transformer Attention Block for YOLOv8
Vision Transformer (ViT-style) block modified for CNN feature maps
"""
import torch
import torch.nn as nn


class TransformerAttention(nn.Module):
    """Transformer Self-Attention block for feature maps."""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )
    
    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # B, HW, C
        x_norm = self.norm(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_attn = x_flat + attn_out
        ff_out = self.ff(x_attn)
        x_out = x_attn + ff_out
        x_out = x_out.transpose(1, 2).reshape(b, c, h, w)
        return x_out


class TransformerC2f(nn.Module):
    """C2f block with Transformer Attention replacing one bottleneck."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList()
        
        # Add transformer attention as one of the bottlenecks
        self.transformer = TransformerAttention(self.c, num_heads=4)
        
        # Add regular bottlenecks
        for i in range(n - 1):
            self.m.append(self._make_bottleneck(self.c, shortcut, g))
    
    def _make_bottleneck(self, c, shortcut, g):
        return nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=g),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, 1, 1, groups=g),
            nn.BatchNorm2d(c),
            nn.SiLU()
        )
    
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend([m(y[-1]) for m in self.m])
        # Apply transformer to the last feature
        y.append(self.transformer(y[-1]))
        return self.cv2(torch.cat(y, 1))

