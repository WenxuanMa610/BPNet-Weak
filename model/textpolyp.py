"""
TextPolyp: Text-guided Polyp Segmentation (MICCAI 2024)
Reference: Text-guided polyp segmentation framework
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


class TextEncoder(nn.Module):
    """Simple text encoder using MLP"""
    def __init__(self, text_dim=512, embed_dim=256):
        super(TextEncoder, self).__init__()
        self.text_embedding = nn.Embedding(1000, text_dim)  # Simple vocabulary
        self.encoder = nn.Sequential(
            nn.Linear(text_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, text_tokens):
        """
        Args:
            text_tokens: (B, seq_len) token indices
        """
        text_embed = self.text_embedding(text_tokens)
        text_feat = text_embed.mean(dim=1)  # Average pooling
        text_feat = self.encoder(text_feat)
        return text_feat


class CrossModalAttention(nn.Module):
    """Cross-modal attention between visual and text features"""
    def __init__(self, visual_dim, text_dim, hidden_dim=256):
        super(CrossModalAttention, self).__init__()
        self.visual_proj = nn.Conv2d(visual_dim, hidden_dim, 1)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.output_proj = nn.Conv2d(hidden_dim, visual_dim, 1)
    
    def forward(self, visual_feat, text_feat):
        """
        Args:
            visual_feat: (B, C, H, W)
            text_feat: (B, D)
        """
        B, C, H, W = visual_feat.shape
        
        # Project visual features
        visual_proj = self.visual_proj(visual_feat)  # (B, hidden_dim, H, W)
        visual_proj = visual_proj.flatten(2).permute(0, 2, 1)  # (B, H*W, hidden_dim)
        
        # Project and expand text features
        text_proj = self.text_proj(text_feat).unsqueeze(1)  # (B, 1, hidden_dim)
        
        # Cross attention
        attn_out, _ = self.attention(visual_proj, text_proj, text_proj)
        attn_out = attn_out.permute(0, 2, 1).view(B, -1, H, W)
        
        # Output projection
        output = self.output_proj(attn_out)
        
        # Residual connection
        output = output + visual_feat
        
        return output


class TextGuidedDecoder(nn.Module):
    """Text-guided decoder block"""
    def __init__(self, in_ch, skip_ch, out_ch, text_dim=256):
        super(TextGuidedDecoder, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.cross_attn = CrossModalAttention(out_ch + skip_ch, text_dim)
        self.conv = nn.Sequential(
            ConvBNReLU(out_ch + skip_ch, out_ch),
            ConvBNReLU(out_ch, out_ch)
        )
    
    def forward(self, x, skip, text_feat):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            x = self.cross_attn(x, text_feat)
        x = self.conv(x)
        return x


class TextPolyp(nn.Module):
    """TextPolyp: Text-guided Polyp Segmentation"""
    
    def __init__(self, num_classes=1, text_prompt="This image contains a polyp"):
        super(TextPolyp, self).__init__()
        
        # Text encoder
        self.text_encoder = TextEncoder(text_dim=512, embed_dim=256)
        
        # Tokenize text prompt (simplified)
        self.register_buffer('text_tokens', torch.tensor([[1, 2, 3, 4, 5, 6]]))  # Dummy tokens
        
        # Visual encoder (ResNet50)
        import torchvision.models as models
        resnet = models.resnet50(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Text-guided decoder
        self.decoder4 = TextGuidedDecoder(2048, 1024, 512)
        self.decoder3 = TextGuidedDecoder(512, 512, 256)
        self.decoder2 = TextGuidedDecoder(256, 256, 128)
        self.decoder1 = TextGuidedDecoder(128, 64, 64)
        
        # Final classifier
        self.final = nn.Sequential(
            ConvBNReLU(64, 64),
            nn.Conv2d(64, num_classes, 1)
        )
    
    def forward(self, x, text_tokens=None):
        B = x.size(0)
        
        # Encode text
        if text_tokens is None:
            text_tokens = self.text_tokens.expand(B, -1)
        text_feat = self.text_encoder(text_tokens)
        
        # Visual encoder
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Text-guided decoder
        d4 = self.decoder4(e4, e3, text_feat)
        d3 = self.decoder3(d4, e2, text_feat)
        d2 = self.decoder2(d3, e1, text_feat)
        d1 = self.decoder1(d2, e0, text_feat)
        
        # Final prediction
        out = self.final(d1)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = TextPolyp()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
