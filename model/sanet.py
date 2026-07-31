"""
SANet: Shuffle Attention Network for Polyp Segmentation (2021)
Reference: https://github.com/plemeri/InSPyReNet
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


class ShuffleAttention(nn.Module):
    """Shuffle Attention Module"""
    def __init__(self, in_ch, groups=8):
        super(ShuffleAttention, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 16, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 16, in_ch, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, h, w = x.size()
        
        # Channel attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        
        # Spatial attention with shuffle
        # Split into groups
        x_groups = x.view(b, self.groups, c // self.groups, h, w)
        x_avg = x_groups.mean(dim=2, keepdim=True)  # (b, groups, 1, h, w)
        x_max, _ = x_groups.max(dim=2, keepdim=True)  # (b, groups, 1, h, w)
        
        # Concatenate avg and max
        spatial_att = torch.cat([x_avg, x_max], dim=2)  # (b, groups, 2, h, w)
        spatial_att = spatial_att.view(b * self.groups, 2, h, w)
        
        # Apply conv to each group
        spatial_att = F.conv2d(spatial_att, torch.ones(2, 1, 7, 7).to(x.device) / 49, 
                               padding=3, groups=2)
        spatial_att = self.sigmoid(spatial_att)  # (b*groups, 2, h, w)
        
        # Take mean of the two channels
        spatial_att = spatial_att.mean(dim=1, keepdim=True)  # (b*groups, 1, h, w)
        
        # Reshape and expand to match input channels
        spatial_att = spatial_att.view(b, self.groups, 1, h, w)
        spatial_att = spatial_att.expand(-1, -1, c // self.groups, -1, -1)
        spatial_att = spatial_att.reshape(b, c, h, w)
        
        # Combine channel and spatial attention
        x = x * channel_att * spatial_att
        
        return x


class PyramidPooling(nn.Module):
    """Pyramid Pooling Module"""
    def __init__(self, in_ch, out_ch, sizes=(1, 2, 3, 6)):
        super(PyramidPooling, self).__init__()
        self.sizes = sizes
        self.stages = nn.ModuleList()
        for size in sizes:
            self.stages.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                ConvBNReLU(in_ch, out_ch // len(sizes), 1)
            ))
        
        # Concat: stages + original feature
        # Total channels = out_ch + in_ch
        self.conv = ConvBNReLU(out_ch + in_ch, out_ch, 3)
    
    def forward(self, x):
        h, w = x.size()[2:]
        priors = [F.interpolate(stage(x), size=(h, w), mode='bilinear', align_corners=False) 
                  for stage in self.stages]
        # Concatenate PPM features with original feature
        priors.append(x)
        
        bottle = self.conv(torch.cat(priors, dim=1))
        return bottle


class SANet(nn.Module):
    """SANet: Shuffle Attention Network"""
    
    def __init__(self, num_classes=1):
        super(SANet, self).__init__()
        
        # Encoder (ResNet50)
        import torchvision.models as models
        resnet = models.resnet50(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Pyramid pooling
        self.ppm = PyramidPooling(2048, 512)
        
        # Shuffle attention modules
        self.sa4 = ShuffleAttention(2048)
        self.sa3 = ShuffleAttention(1024)
        self.sa2 = ShuffleAttention(512)
        self.sa1 = ShuffleAttention(256)
        
        # Decoder
        # PPM output: 512, e3: 1024, concat: 1536
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv4 = ConvBNReLU(256 + 1024, 256)
        
        # d4: 256, e2: 512, concat: 768
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = ConvBNReLU(128 + 512, 128)
        
        # d3: 128, e1: 256, concat: 384
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = ConvBNReLU(64 + 256, 64)
        
        # d2: 64, e0: 64, concat: 128
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = ConvBNReLU(32 + 64, 32)
        
        # Final
        self.final = nn.Sequential(
            ConvBNReLU(32, 32),
            nn.Conv2d(32, num_classes, 1)
        )
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Apply shuffle attention
        e4 = self.sa4(e4)
        e3 = self.sa3(e3)
        e2 = self.sa2(e2)
        e1 = self.sa1(e1)
        
        # Pyramid pooling
        p = self.ppm(e4)
        
        # Decoder
        d4 = self.up4(p)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.conv4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.conv3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.conv2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e0], dim=1)
        d1 = self.conv1(d1)
        
        # Final prediction
        out = self.final(d1)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = SANet()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
