import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class TransformerBottleneck(nn.Module):
    def __init__(self, dim=256, depth=4, heads=4, mlp_dim=512):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
            activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        out = self.transformer(tokens)
        return out.transpose(1, 2).view(B, C, H, W)

class TransUNet(nn.Module):
    """
    TransUNet (Chen et al., arXiv 2021) lightweight equivalent:
    CNN encoder (ResNet/Conv style) + Transformer bottleneck + Cascaded Upsampler decoder.
    """
    def __init__(self, in_channels=3, num_classes=1, channels=[32, 64, 128, 256]):
        super().__init__()
        # CNN Encoder
        self.enc1 = nn.Sequential(ConvBlock(in_channels, channels[0]), ConvBlock(channels[0], channels[0]))
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(ConvBlock(channels[0], channels[1]), ConvBlock(channels[1], channels[1]))
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(ConvBlock(channels[1], channels[2]), ConvBlock(channels[2], channels[2]))
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = nn.Sequential(ConvBlock(channels[2], channels[3]), ConvBlock(channels[3], channels[3]))
        self.pool4 = nn.MaxPool2d(2)

        # Transformer bottleneck at 16x16 resolution
        self.transformer = TransformerBottleneck(dim=channels[3], depth=4, heads=4, mlp_dim=512)

        # Cascaded Decoder
        self.up4 = nn.ConvTranspose2d(channels[3], channels[2], kernel_size=2, stride=2)
        self.dec4 = nn.Sequential(ConvBlock(channels[2] + channels[3], channels[2]), ConvBlock(channels[2], channels[2]))

        self.up3 = nn.ConvTranspose2d(channels[2], channels[1], kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(ConvBlock(channels[1] + channels[2], channels[1]), ConvBlock(channels[1], channels[1]))

        self.up2 = nn.ConvTranspose2d(channels[1], channels[0], kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(ConvBlock(channels[0] + channels[1], channels[0]), ConvBlock(channels[0], channels[0]))

        self.final = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)         # 256x256
        e2 = self.enc2(self.pool1(e1))  # 128x128
        e3 = self.enc3(self.pool2(e2))  # 64x64
        e4 = self.enc4(self.pool3(e3))  # 32x32
        
        b = self.pool4(e4)        # 16x16
        b = self.transformer(b)   # 16x16

        d4 = self.up4(b)          # 32x32
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)         # 64x64
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)         # 128x128
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        # Final upsample to 256x256
        out = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        logits = self.final(out)
        return {'logits': logits}
