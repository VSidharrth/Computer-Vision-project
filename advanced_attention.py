"""
Advanced Attention Mechanisms for Each Model
- YOLOv8: Multi-Scale Attention, Channel-Spatial Attention
- Faster R-CNN: ROI Attention, Feature Pyramid Attention
- SSD: Multi-Head Attention, Adaptive Attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleAttention(nn.Module):
    """Multi-scale attention for YOLOv8."""
    def __init__(self, channels):
        super(MultiScaleAttention, self).__init__()
        self.channel_att = ChannelAttention(channels)
        self.spatial_att = SpatialAttention()
        
        # Multi-scale convolutions
        self.conv1x1 = nn.Conv2d(channels, channels, 1)
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv5x5 = nn.Conv2d(channels, channels, 5, padding=2)
        
        self.fusion = nn.Conv2d(channels * 3, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        # Multi-scale features
        f1 = self.conv1x1(x)
        f3 = self.conv3x3(x)
        f5 = self.conv5x5(x)
        
        # Fuse multi-scale
        fused = torch.cat([f1, f3, f5], dim=1)
        fused = self.fusion(fused)
        fused = self.bn(fused)
        fused = self.relu(fused)
        
        # Apply attention
        x = self.channel_att(fused)
        x = self.spatial_att(x)
        
        return x + fused  # Residual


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
    """Spatial Attention."""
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


class ROIAttention(nn.Module):
    """ROI Attention for Faster R-CNN."""
    def __init__(self, in_channels, reduction=16):
        super(ROIAttention, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        x = self.conv(x)
        return x


class FeaturePyramidAttention(nn.Module):
    """Feature Pyramid Attention for Faster R-CNN."""
    def __init__(self, channels_list):
        super(FeaturePyramidAttention, self).__init__()
        self.attention_modules = nn.ModuleList([
            ChannelAttention(ch) for ch in channels_list
        ])
        self.fusion = nn.Conv2d(sum(channels_list), channels_list[0], 1)
    
    def forward(self, features):
        # Apply attention to each level
        attended = [att(feat) for att, feat in zip(self.attention_modules, features)]
        
        # Upsample and fuse
        upsampled = []
        for feat in attended:
            upsampled.append(F.interpolate(feat, size=attended[0].shape[2:], mode='bilinear', align_corners=False))
        
        fused = torch.cat(upsampled, dim=1)
        fused = self.fusion(fused)
        return fused


class AdaptiveAttention(nn.Module):
    """Adaptive Attention for SSD."""
    def __init__(self, channels):
        super(AdaptiveAttention, self).__init__()
        self.channel_att = ChannelAttention(channels)
        self.spatial_att = SpatialAttention()
        
        # Adaptive weight
        self.adaptive_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 2, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        # Channel attention
        x_ch = self.channel_att(x)
        
        # Spatial attention
        x_sp = self.spatial_att(x)
        
        # Adaptive fusion
        weights = self.adaptive_weight(x)
        out = weights[:, 0:1, :, :] * x_ch + weights[:, 1:2, :, :] * x_sp
        
        return out + x  # Residual


class SelfAttentionBlock(nn.Module):
    """Self-Attention Block for all models."""
    def __init__(self, in_channels, reduction=8):
        super(SelfAttentionBlock, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        batch_size, C, H, W = x.size()
        
        proj_query = self.query_conv(x).view(batch_size, -1, W * H).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, W * H)
        proj_value = self.value_conv(x).view(batch_size, -1, W * H)
        
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return self.gamma * out + x


class DualAttention(nn.Module):
    """Dual Attention (Channel + Spatial) for improved performance."""
    def __init__(self, in_channels, reduction=16):
        super(DualAttention, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention()
        # Enhanced with separable convolution
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, in_channels, 1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        residual = x
        # Channel attention
        x = self.channel_att(x)
        # Spatial attention
        x = self.spatial_att(x)
        # Separable conv refinement
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.gamma * x + residual  # Weighted residual

