"""
CaraNet: Context Axial Reverse Attention Network (2021)
Reference: https://github.com/AngeLou/CaraNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class AxialAttention(nn.Module):
    """Axial Attention Module"""
    def __init__(self, in_ch, heads=4):
        super(AxialAttention, self).__init__()
        self.heads = heads
        self.head_dim = in_ch // heads
        
        self.qkv_conv = nn.Conv2d(in_ch, in_ch * 3, 1)
        self.out_conv = nn.Conv2d(in_ch, in_ch, 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv_conv(x)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for multi-head attention
        q = q.view(B, self.heads, self.head_dim, H, W)
        k = k.view(B, self.heads, self.head_dim, H, W)
        v = v.view(B, self.heads, self.head_dim, H, W)
        
        # Height-wise attention
        q_h = q.permute(0, 1, 3, 2, 4).reshape(B * self.heads * H, self.head_dim, W)
        k_h = k.permute(0, 1, 3, 2, 4).reshape(B * self.heads * H, self.head_dim, W)
        v_h = v.permute(0, 1, 3, 2, 4).reshape(B * self.heads * H, self.head_dim, W)
        
        attn_h = F.softmax(torch.bmm(q_h.transpose(1, 2), k_h) / (self.head_dim ** 0.5), dim=-1)
        out_h = torch.bmm(v_h, attn_h.transpose(1, 2))
        out_h = out_h.view(B, self.heads, H, self.head_dim, W).permute(0, 1, 3, 2, 4)
        
        # Width-wise attention
        q_w = q.permute(0, 1, 4, 2, 3).reshape(B * self.heads * W, self.head_dim, H)
        k_w = k.permute(0, 1, 4, 2, 3).reshape(B * self.heads * W, self.head_dim, H)
        v_w = v.permute(0, 1, 4, 2, 3).reshape(B * self.heads * W, self.head_dim, H)
        
        attn_w = F.softmax(torch.bmm(q_w.transpose(1, 2), k_w) / (self.head_dim ** 0.5), dim=-1)
        out_w = torch.bmm(v_w, attn_w.transpose(1, 2))
        out_w = out_w.view(B, self.heads, W, self.head_dim, H).permute(0, 1, 3, 4, 2)
        
        # Combine
        out = out_h + out_w
        out = out.reshape(B, C, H, W)
        out = self.out_conv(out)
        
        return out


class ReverseAttention(nn.Module):
    """Reverse Attention Module - Fixed version"""
    def __init__(self, in_ch):
        super(ReverseAttention, self).__init__()
        self.in_ch = in_ch
        # Output should maintain input channels for next layer
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 4, 3, padding=1),
            nn.BatchNorm2d(in_ch // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, in_ch, 3, padding=1),  # Output same channels as input
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True)
        )
        # Side output for supervision
        self.side_conv = nn.Conv2d(in_ch, 1, 1)
    
    def forward(self, x, map):
        # Reverse attention
        rmap = 1 - torch.sigmoid(map)
        rmap = F.interpolate(rmap, size=x.size()[2:], mode='bilinear', align_corners=False)
        rmap = rmap.expand(-1, x.size(1), -1, -1)
        
        # Apply reverse attention
        x_attended = x * rmap
        x_processed = self.conv(x_attended)
        
        # Residual connection
        x_out = x + x_processed
        
        # Generate side output for next RA module
        side_out = self.side_conv(x_out)
        
        return x_out, side_out


class CaraNet(nn.Module):
    """CaraNet: Context Axial Reverse Attention Network"""
    
    def __init__(self, num_classes=1):
        super(CaraNet, self).__init__()
        
        # Encoder (ResNet34)
        import torchvision.models as models
        resnet = models.resnet34(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Axial attention
        self.axial4 = AxialAttention(512)
        self.axial3 = AxialAttention(256)
        self.axial2 = AxialAttention(128)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        
        self.conv4 = ConvBlock(512, 256)
        self.conv3 = ConvBlock(256, 128)
        self.conv2 = ConvBlock(128, 64)
        
        # Reverse attention
        self.ra4 = ReverseAttention(256)
        self.ra3 = ReverseAttention(128)
        self.ra2 = ReverseAttention(64)
        
        # Final
        self.final = nn.Conv2d(64, num_classes, 1)
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Apply axial attention
        e4 = self.axial4(e4)
        e3 = self.axial3(e3)
        e2 = self.axial2(e2)
        
        # Decoder with reverse attention
        d4 = self.up4(e4)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.conv4(d4)
        # Initialize with zeros for first RA
        init_map = torch.zeros(d4.size(0), 1, d4.size(2), d4.size(3)).to(x.device)
        ra4_feat, ra4_out = self.ra4(d4, init_map)
        
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.conv3(d3)
        ra3_feat, ra3_out = self.ra3(d3, ra4_out)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.conv2(d2)
        ra2_feat, ra2_out = self.ra2(d2, ra3_out)
        
        # Final prediction
        out = self.final(ra2_feat)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = CaraNet()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
