"""
Custom YOLOv8 with Integrated Attention
Enhances YOLOv8 architecture with attention for better human detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv, C2f, Detect

# Import attention modules
from advanced_attention import MultiScaleAttention, DualAttention, SelfAttentionBlock


class AttentionC2f(C2f):
    """C2f block with integrated attention."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        # Add attention after C2f
        self.attention = DualAttention(c2)
    
    def forward(self, x):
        x = super().forward(x)
        x = self.attention(x)
        return x


class AttentionConv(Conv):
    """Conv block with attention."""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__(c1, c2, k, s, p, g, d, act)
        if c1 == c2:  # Only add attention if same channels
            self.attention = MultiScaleAttention(c2)
        else:
            self.attention = None
    
    def forward(self, x):
        x = super().forward(x)
        if self.attention is not None:
            x = self.attention(x)
        return x

