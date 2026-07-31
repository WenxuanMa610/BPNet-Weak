"""
SEPNet: Semantic-Enhanced Pyramid Network for Polyp Segmentation (TCSVT 2024)
Reference: SEPNet - A semantic-enhanced pyramid network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SemanticEnhancementModule(nn.Module):
    """Semantic Enhancement Module for feature refinement"""
    def __init__(self, in_ch, out_ch):
        super(SemanticEnhancementModule, self).__init__()
        
        # Multi-scale context aggregation
        self.conv1x1 = ConvBNReLU(in_ch, out_ch // 4, 1, padding=0)
        self.conv3x3 = ConvBNReLU(in_ch, out_ch // 4, 3, padding=1)
        self.conv5x5 = ConvBNReLU(in_ch, out_ch // 4, 5, padding=2)
        self.conv7x7 = ConvBNReLU(in_ch, out_ch // 4, 7, padding=3)
        
        # Channel attention
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 16, out_ch, 1),
            nn.Sigmoid()
        )
        
        # Fusion
        self.fusion = ConvBNReLU(out_ch, out_ch, 3)
    
    def forward(self, x):
        # Multi-scale features
        f1 = self.conv1x1(x)
        f2 = self.conv3x3(x)
        f3 = self.conv5x5(x)
        f4 = self.conv7x7(x)
        
        # Concatenate
        feat = torch.cat([f1, f2, f3, f4], dim=1)
        
        # Channel attention
        att = self.channel_att(feat)
        feat = feat * att
        
        # Fusion
        out = self.fusion(feat)
        
        return out


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module for global context"""
    def __init__(self, in_ch, out_ch, sizes=(1, 2, 3, 6)):
        super(PyramidPoolingModule, self).__init__()
        self.stages = nn.ModuleList()
        for size in sizes:
            self.stages.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                ConvBNReLU(in_ch, out_ch // len(sizes), 1)
            ))
        
        self.conv = ConvBNReLU(out_ch + in_ch, out_ch, 3)
    
    def forward(self, x):
        h, w = x.size()[2:]
        priors = [F.interpolate(stage(x), size=(h, w), mode='bilinear', align_corners=False) 
                  for stage in self.stages] + [x]
        
        bottle = self.conv(torch.cat(priors, dim=1))
        return bottle


class BoundaryRefinementModule(nn.Module):
    """Boundary Refinement Module"""
    def __init__(self, in_ch):
        super(BoundaryRefinementModule, self).__init__()
        self.conv1 = ConvBNReLU(in_ch, in_ch // 2, 3)
        self.conv2 = ConvBNReLU(in_ch // 2, in_ch // 2, 3, dilation=2, padding=2)
        self.conv3 = ConvBNReLU(in_ch // 2, in_ch, 1, padding=0)
    
    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x + residual


class SEPNet(nn.Module):
    """SEPNet: Semantic-Enhanced Pyramid Network"""
    
    def __init__(self, num_classes=1):
        super(SEPNet, self).__init__()
        
        # Encoder (ResNet50)
        import torchvision.models as models
        resnet = models.resnet50(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Semantic enhancement modules
        self.sem4 = SemanticEnhancementModule(2048, 512)
        self.sem3 = SemanticEnhancementModule(1024, 256)
        self.sem2 = SemanticEnhancementModule(512, 128)
        self.sem1 = SemanticEnhancementModule(256, 64)
        
        # Pyramid pooling
        self.ppm = PyramidPoolingModule(512, 256)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        
        self.conv4 = ConvBNReLU(128 + 256, 128)
        self.conv3 = ConvBNReLU(64 + 128, 64)
        self.conv2 = ConvBNReLU(32 + 64, 32)
        self.conv1 = ConvBNReLU(16 + 64, 16)
        
        # Boundary refinement
        self.br = BoundaryRefinementModule(16)
        
        # Final
        self.final = nn.Sequential(
            ConvBNReLU(16, 16),
            nn.Conv2d(16, num_classes, 1)
        )
        
        # Deep supervision
        self.aux4 = nn.Conv2d(128, num_classes, 1)
        self.aux3 = nn.Conv2d(64, num_classes, 1)
        self.aux2 = nn.Conv2d(32, num_classes, 1)
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Semantic enhancement
        e4 = self.sem4(e4)
        e3 = self.sem3(e3)
        e2 = self.sem2(e2)
        e1 = self.sem1(e1)
        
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
        
        # Boundary refinement
        d1 = self.br(d1)
        
        # Final prediction
        out = self.final(d1)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        # Deep supervision outputs
        if self.training:
            aux4 = F.interpolate(self.aux4(d4), size=x.size()[2:], mode='bilinear', align_corners=False)
            aux3 = F.interpolate(self.aux3(d3), size=x.size()[2:], mode='bilinear', align_corners=False)
            aux2 = F.interpolate(self.aux2(d2), size=x.size()[2:], mode='bilinear', align_corners=False)
            return out, aux2, aux3, aux4
        
        return out


if __name__ == '__main__':
    model = SEPNet()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    if isinstance(y, tuple):
        print(f"Main output: {y[0].shape}, Aux outputs: {[aux.shape for aux in y[1:]]}")
    else:
        print(y.shape)
