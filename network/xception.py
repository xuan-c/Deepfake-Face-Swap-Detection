"""
XceptionNet for Deepfake Detection
基於原始 XceptionNet，加入頻域 DCT 特徵提升泛化能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   stride, padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1,
                 start_with_relu=True, grow_first=True):
        super().__init__()
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=True)
        rep = []
        filters = in_filters
        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for i in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))

        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)
        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp
        x += skip
        return x


class DCTFeatureExtractor(nn.Module):
    """
    頻域特徵提取器
    Deepfake 在頻域（DCT）會留下 GAN 的生成痕跡
    提取頻域特徵可以大幅提升跨資料集泛化能力
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.out_dim = 32 * 8 * 8  # 2048

    def forward(self, x):
        # 轉灰階
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        gray = gray.unsqueeze(1)

        # 簡化 DCT：用 FFT 取絕對值的 log 作為頻域特徵
        fft = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.log(torch.abs(fft_shift) + 1e-8)

        # 正規化到 [0,1]
        mag_min = magnitude.flatten(1).min(1)[0].view(-1, 1, 1, 1)
        mag_max = magnitude.flatten(1).max(1)[0].view(-1, 1, 1, 1)
        magnitude = (magnitude - mag_min) / (mag_max - mag_min + 1e-8)

        feat = self.conv(magnitude)
        feat = feat.flatten(1)
        return feat


class XceptionNet(nn.Module):
    """
    改進版 XceptionNet
    - 原始 XceptionNet 空間特徵
    - 加入 DCT 頻域特徵（提升泛化能力）
    - Fusion 層融合兩種特徵
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        # ── Entry Flow ──
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)

        # ── Middle Flow ──
        self.block4  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block8  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9  = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)

        # ── Exit Flow ──
        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)
        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)

        # ── DCT 頻域分支 ──
        self.dct = DCTFeatureExtractor()

        # ── Fusion + Classifier ──
        spatial_dim = 2048
        dct_dim = self.dct.out_dim  # 2048

        self.fusion = nn.Sequential(
            nn.Linear(spatial_dim + dct_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # ── 空間分支 ──
        s = self.relu(self.bn1(self.conv1(x)))
        s = self.relu(self.bn2(self.conv2(s)))

        s = self.block1(s)
        s = self.block2(s)
        s = self.block3(s)
        s = self.block4(s)
        s = self.block5(s)
        s = self.block6(s)
        s = self.block7(s)
        s = self.block8(s)
        s = self.block9(s)
        s = self.block10(s)
        s = self.block11(s)
        s = self.block12(s)

        s = self.relu(self.bn3(self.conv3(s)))
        s = self.relu(self.bn4(self.conv4(s)))
        s = F.adaptive_avg_pool2d(s, (1, 1))
        s = s.flatten(1)  # (B, 2048)

        # ── 頻域分支 ──
        d = self.dct(x)   # (B, 2048)

        # ── Fusion ──
        fused = torch.cat([s, d], dim=1)  # (B, 4096)
        fused = self.fusion(fused)         # (B, 256)
        out = self.classifier(fused)       # (B, 2)

        return out

    def get_spatial_features(self, x):
        """給 Grad-CAM 用，回傳最後一個 conv block 的 feature map"""
        s = self.relu(self.bn1(self.conv1(x)))
        s = self.relu(self.bn2(self.conv2(s)))
        s = self.block1(s)
        s = self.block2(s)
        s = self.block3(s)
        s = self.block4(s)
        s = self.block5(s)
        s = self.block6(s)
        s = self.block7(s)
        s = self.block8(s)
        s = self.block9(s)
        s = self.block10(s)
        s = self.block11(s)
        s = self.block12(s)
        s = self.relu(self.bn3(self.conv3(s)))
        s = self.relu(self.bn4(self.conv4(s)))
        return s


def build_model(num_classes=2, pretrained=False):
    model = XceptionNet(num_classes=num_classes)
    return model


if __name__ == '__main__':
    model = build_model()
    x = torch.randn(2, 3, 299, 299)
    out = model(x)
    print(f'Input:  {x.shape}')
    print(f'Output: {out.shape}')
    total = sum(p.numel() for p in model.parameters())
    print(f'Total params: {total/1e6:.1f}M')