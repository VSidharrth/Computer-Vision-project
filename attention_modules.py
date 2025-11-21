"""
Attention Mechanisms for Object Detection Models
- Self-Attention
- Channel Attention (SE)
- Spatial Attention
- Cross-Attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Self-Attention mechanism for feature maps."""
    def __init__(self, in_channels, reduction=8):
        super(SelfAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        
        # Query, Key, Value projections
        self.query_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        """
        Args:
            x: input feature maps (B, C, H, W)
        Returns:
            out: self attention value + input feature
        """
        batch_size, C, height, width = x.size()
        
        # Generate query, key, value
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)  # B x N x C'
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)  # B x C' x N
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)  # B x C x N
        
        # Attention map
        energy = torch.bmm(proj_query, proj_key)  # B x N x N
        attention = self.softmax(energy)
        
        # Apply attention to values
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # B x C x N
        out = out.view(batch_size, C, height, width)
        
        # Residual connection
        out = self.gamma * out + x
        return out


class ChannelAttention(nn.Module):
    """Channel Attention (Squeeze-and-Excitation)."""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """Spatial Attention mechanism."""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_att = torch.cat([avg_out, max_out], dim=1)
        x_att = self.conv(x_att)
        return x * self.sigmoid(x_att)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial)."""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class CrossAttention(nn.Module):
    """Cross-Attention between two feature maps."""
    def __init__(self, in_channels, reduction=8):
        super(CrossAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x, y):
        """
        Args:
            x: query feature map
            y: key/value feature map
        """
        batch_size, C, H, W = x.size()
        
        # Query from x, Key and Value from y
        proj_query = self.query_conv(x).view(batch_size, -1, W * H).permute(0, 2, 1)
        proj_key = self.key_conv(y).view(batch_size, -1, W * H)
        proj_value = self.value_conv(y).view(batch_size, -1, W * H)
        
        # Attention
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return self.gamma * out + x


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention."""
    def __init__(self, in_channels, num_heads=8, reduction=8):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = (in_channels // reduction) // num_heads
        
        self.query_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        batch_size, C, H, W = x.size()
        
        # Generate Q, K, V
        Q = self.query_conv(x).view(batch_size, self.num_heads, -1, H * W).permute(0, 1, 3, 2)
        K = self.key_conv(x).view(batch_size, self.num_heads, -1, H * W)
        V = self.value_conv(x).view(batch_size, self.num_heads, -1, H * W).permute(0, 1, 3, 2)
        
        # Scaled dot-product attention
        energy = torch.matmul(Q, K) / (self.head_dim ** 0.5)
        attention = self.softmax(energy)
        
        out = torch.matmul(attention, V)
        out = out.permute(0, 1, 3, 2).contiguous().view(batch_size, C, H, W)
        
        return self.gamma * out + x

