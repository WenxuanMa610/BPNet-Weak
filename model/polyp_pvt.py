"""
Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformer (2021)
Reference: https://github.com/DengPingFan/Polyp-PVT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class Attention(nn.Module):
    """Multi-head Self Attention"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    """Transformer Block"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, 
                             attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PyramidVisionTransformer(nn.Module):
    """Pyramid Vision Transformer"""
    def __init__(self, img_size=352, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dims=[64, 128, 256, 512], num_heads=[1, 2, 4, 8],
                 mlp_ratios=[4, 4, 4, 4], drop_rate=0., attn_drop_rate=0.,
                 depths=[3, 4, 6, 3]):
        super().__init__()
        
        self.depths = depths
        
        # Patch embedding for each stage
        self.patch_embed1 = PatchEmbed(img_size, patch_size, in_chans, embed_dims[0])
        self.patch_embed2 = PatchEmbed(img_size // 4, 2, embed_dims[0], embed_dims[1])
        self.patch_embed3 = PatchEmbed(img_size // 8, 2, embed_dims[1], embed_dims[2])
        self.patch_embed4 = PatchEmbed(img_size // 16, 2, embed_dims[2], embed_dims[3])
        
        # Transformer blocks
        self.blocks1 = nn.ModuleList([
            Block(embed_dims[0], num_heads[0], mlp_ratios[0], drop=drop_rate, attn_drop=attn_drop_rate)
            for _ in range(depths[0])
        ])
        self.blocks2 = nn.ModuleList([
            Block(embed_dims[1], num_heads[1], mlp_ratios[1], drop=drop_rate, attn_drop=attn_drop_rate)
            for _ in range(depths[1])
        ])
        self.blocks3 = nn.ModuleList([
            Block(embed_dims[2], num_heads[2], mlp_ratios[2], drop=drop_rate, attn_drop=attn_drop_rate)
            for _ in range(depths[2])
        ])
        self.blocks4 = nn.ModuleList([
            Block(embed_dims[3], num_heads[3], mlp_ratios[3], drop=drop_rate, attn_drop=attn_drop_rate)
            for _ in range(depths[3])
        ])
        
        # Norm layers
        self.norm1 = nn.LayerNorm(embed_dims[0])
        self.norm2 = nn.LayerNorm(embed_dims[1])
        self.norm3 = nn.LayerNorm(embed_dims[2])
        self.norm4 = nn.LayerNorm(embed_dims[3])
    
    def forward(self, x):
        outputs = []
        
        # Stage 1
        x = self.patch_embed1(x)
        for blk in self.blocks1:
            x = blk(x)
        x = self.norm1(x)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        outputs.append(x)
        
        # Stage 2
        x = self.patch_embed2(x)
        for blk in self.blocks2:
            x = blk(x)
        x = self.norm2(x)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        outputs.append(x)
        
        # Stage 3
        x = self.patch_embed3(x)
        for blk in self.blocks3:
            x = blk(x)
        x = self.norm3(x)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        outputs.append(x)
        
        # Stage 4
        x = self.patch_embed4(x)
        for blk in self.blocks4:
            x = blk(x)
        x = self.norm4(x)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        outputs.append(x)
        
        return outputs


class PolypPVT(nn.Module):
    """Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformer"""
    
    def __init__(self, num_classes=1):
        super(PolypPVT, self).__init__()
        
        # PVT Encoder
        self.encoder = PyramidVisionTransformer(
            img_size=352,
            patch_size=4,
            in_chans=3,
            embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4],
            depths=[2, 2, 2, 2]
        )
        
        # Decoder
        self.decoder4 = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.decoder3 = nn.Sequential(
            nn.Conv2d(320 + 256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.decoder2 = nn.Sequential(
            nn.Conv2d(128 + 128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.decoder1 = nn.Sequential(
            nn.Conv2d(64 + 64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Final
        self.final = nn.Conv2d(32, num_classes, 1)
    
    def forward(self, x):
        # Encoder
        features = self.encoder(x)
        f1, f2, f3, f4 = features
        
        # Decoder
        d4 = self.decoder4(f4)
        d4 = F.interpolate(d4, size=f3.shape[2:], mode='bilinear', align_corners=False)
        
        d3 = torch.cat([d4, f3], dim=1)
        d3 = self.decoder3(d3)
        d3 = F.interpolate(d3, size=f2.shape[2:], mode='bilinear', align_corners=False)
        
        d2 = torch.cat([d3, f2], dim=1)
        d2 = self.decoder2(d2)
        d2 = F.interpolate(d2, size=f1.shape[2:], mode='bilinear', align_corners=False)
        
        d1 = torch.cat([d2, f1], dim=1)
        d1 = self.decoder1(d1)
        
        # Final prediction
        out = self.final(d1)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = PolypPVT()
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print(y.shape)
