"""
ACSNet: An Automatic Segmentation Network for Colonoscopy Images (2020)
Reference: https://github.com/MengyangPu/EDN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_ch, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // reduction, in_ch, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_ch, reduction=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_ch, reduction)
        self.spatial_attention = SpatialAttention()
    
    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class DecoderBlock(nn.Module):
    """Decoder Block with Attention"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super(DecoderBlock, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvBNReLU(out_ch + skip_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )
        self.attention = CBAM(out_ch + skip_ch)
    
    def forward(self, x, skip):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            x = x * self.attention(x)
        x = self.conv(x)
        return x


class ACSNet(nn.Module):
    """ACSNet: Attention-based Colonoscopy Segmentation Network"""
    
    def __init__(self, num_classes=1):
        super(ACSNet, self).__init__()
        
        # Encoder (ResNet50)
        import torchvision.models as models
        resnet = models.resnet50(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Attention modules
        self.att4 = CBAM(2048)
        self.att3 = CBAM(1024)
        self.att2 = CBAM(512)
        self.att1 = CBAM(256)
        
        # Decoder
        self.decoder4 = DecoderBlock(2048, 1024, 512)
        self.decoder3 = DecoderBlock(512, 512, 256)
        self.decoder2 = DecoderBlock(256, 256, 128)
        self.decoder1 = DecoderBlock(128, 64, 64)
        
        # Final classifier
        self.final = nn.Sequential(
            ConvBNReLU(64, 64),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Apply attention
        e4 = self.att4(e4)
        e3 = self.att3(e3)
        e2 = self.att2(e2)
        e1 = self.att1(e1)
        
        # Decoder
        d4 = self.decoder4(e4, e3)
        d3 = self.decoder3(d4, e2)
        d2 = self.decoder2(d3, e1)
        d1 = self.decoder1(d2, e0)
        
        # Final prediction
        out = self.final(d1)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = ACSNet()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
