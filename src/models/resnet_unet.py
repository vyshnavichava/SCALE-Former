import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class ResNet34UNet(nn.Module):
    """
    ImageNet-pretrained ResNet34 U-Net baseline for fair comparison
    against transformer-based architectures with pretrained backbones.
    """
    def __init__(self, in_channels=3, num_classes=1, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model(
            'resnet34',
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels
        )
        # ResNet34 feature channels: [64, 64, 128, 256, 512]
        # strides:                   [ 2,  4,   8,  16,  32]
        
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(256 + 256, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(64 + 64, 64)

        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64 + 64, 64)

        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        feats = self.encoder(x)
        # feats[0]: 64 ch, H/2
        # feats[1]: 64 ch, H/4
        # feats[2]: 128 ch, H/8
        # feats[3]: 256 ch, H/16
        # feats[4]: 512 ch, H/32

        d4 = self.up4(feats[4])
        d4 = torch.cat([d4, feats[3]], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, feats[2]], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, feats[1]], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, feats[0]], dim=1)
        d1 = self.dec1(d1)

        out = self.final_up(d1)
        logits = self.head(out)
        return logits
