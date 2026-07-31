"""
PraNet: Parallel Reverse Attention Network for Polyp Segmentation (MICCAI 2020)
Reference: https://github.com/DengPingFan/PraNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class RFB_modified(nn.Module):
    """Receptive Field Block"""
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        return x


class ReverseAttention(nn.Module):
    """Reverse Attention Module"""
    def __init__(self, in_channel):
        super(ReverseAttention, self).__init__()
        self.conv1 = BasicConv2d(in_channel, 256, 1)
        self.conv2 = BasicConv2d(256, 256, kernel_size=(1, 7), padding=(0, 3))
        self.conv3 = BasicConv2d(256, 256, kernel_size=(7, 1), padding=(3, 0))
        self.conv4 = BasicConv2d(256, 1, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, map):
        # x: feature, map: saliency map
        x = self.conv1(x)
        map = F.interpolate(map, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        # Reverse attention
        rmap = -1 * (torch.sigmoid(map)) + 1
        rmap = rmap.expand(-1, 256, -1, -1).mul(x)
        rmap = self.relu(rmap)
        
        rmap = self.conv2(rmap)
        rmap = self.conv3(rmap)
        rmap = self.conv4(rmap)
        
        # Add residual
        rmap = rmap + map
        
        return rmap


class PraNet(nn.Module):
    """PraNet: Parallel Reverse Attention Network"""
    
    def __init__(self, channel=32):
        super(PraNet, self).__init__()
        
        # Backbone (ResNet50)
        import torchvision.models as models
        resnet = models.resnet50(pretrained=True)
        
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # Reduce channels
        self.rfb2 = RFB_modified(512, channel)
        self.rfb3 = RFB_modified(1024, channel)
        self.rfb4 = RFB_modified(2048, channel)
        
        # Aggregation
        self.agg1 = ReverseAttention(channel)
        self.agg2 = ReverseAttention(channel)
        self.agg3 = ReverseAttention(channel)
        self.agg4 = ReverseAttention(channel)
        
        # Upsampling
        self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        
    def forward(self, x):
        # Encoder
        x0 = self.layer0(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        
        # RFB
        x2_rfb = self.rfb2(x2)
        x3_rfb = self.rfb3(x3)
        x4_rfb = self.rfb4(x4)
        
        # Decoder with reverse attention
        ra5_feat = self.agg4(x4_rfb, torch.zeros(x4_rfb.size(0), 1, x4_rfb.size(2), x4_rfb.size(3)).to(x.device))
        
        ra4_feat = self.agg3(x3_rfb, ra5_feat)
        ra4_feat = F.interpolate(ra4_feat, scale_factor=2, mode='bilinear', align_corners=False)
        
        ra3_feat = self.agg2(x2_rfb, ra4_feat)
        ra3_feat = F.interpolate(ra3_feat, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Final prediction
        pred = F.interpolate(ra3_feat, scale_factor=4, mode='bilinear', align_corners=False)
        
        return pred


if __name__ == '__main__':
    model = PraNet()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
