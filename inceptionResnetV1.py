import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))
 
 
class Block35(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
 
        self.branch0 = BasicConv2d(256, 32, kernel_size=1)
 
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1),
            BasicConv2d(32, 32, kernel_size=3, padding=1),
        )
 
        self.branch2 = nn.Sequential(
            BasicConv2d(256, 32, kernel_size=1),
            BasicConv2d(32, 32, kernel_size=3, padding=1),
            BasicConv2d(32, 32, kernel_size=3, padding=1),
        )
 
        self.conv2d = nn.Conv2d(96, 256, kernel_size=1)  # linear projection, no BN/ReLU
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, x):
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        mixed = torch.cat([b0, b1, b2], dim=1)
        residual = self.conv2d(mixed)
        return self.relu(x + self.scale * residual)
 
 
class Block17(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
 
        self.branch0 = BasicConv2d(896, 128, kernel_size=1)
 
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 128, kernel_size=1),
            BasicConv2d(128, 128, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(128, 128, kernel_size=(7, 1), padding=(3, 0)),
        )
 
        self.conv2d = nn.Conv2d(256, 896, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, x):
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        mixed = torch.cat([b0, b1], dim=1)
        residual = self.conv2d(mixed)
        return self.relu(x + self.scale * residual)
 
 
class Block8(nn.Module):
    def __init__(self, scale=1.0, no_relu=False):
        super().__init__()
        self.scale = scale
        self.no_relu = no_relu
 
        self.branch0 = BasicConv2d(1792, 192, kernel_size=1)
 
        self.branch1 = nn.Sequential(
            BasicConv2d(1792, 192, kernel_size=1),
            BasicConv2d(192, 192, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(192, 192, kernel_size=(3, 1), padding=(1, 0)),
        )
 
        self.conv2d = nn.Conv2d(384, 1792, kernel_size=1)
        self.relu = nn.ReLU(inplace=True) if not no_relu else None
 
    def forward(self, x):
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        mixed = torch.cat([b0, b1], dim=1)
        residual = self.conv2d(mixed)
        out = x + self.scale * residual
        return self.relu(out) if self.relu is not None else out
 
 
class Mixed_6a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = BasicConv2d(256, 384, kernel_size=3, stride=2)
 
        self.branch1 = nn.Sequential(
            BasicConv2d(256, 192, kernel_size=1),
            BasicConv2d(192, 192, kernel_size=3, padding=1),
            BasicConv2d(192, 256, kernel_size=3, stride=2),
        )
 
        self.branch2 = nn.MaxPool2d(3, stride=2)
 
    def forward(self, x):
        return torch.cat([self.branch0(x), self.branch1(x), self.branch2(x)], dim=1)
 
 
class Mixed_7a(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch0 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1),
            BasicConv2d(256, 384, kernel_size=3, stride=2),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2),
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(896, 256, kernel_size=1),
            BasicConv2d(256, 256, kernel_size=3, padding=1),
            BasicConv2d(256, 256, kernel_size=3, stride=2),
        )
        self.branch3 = nn.MaxPool2d(3, stride=2)
 
    def forward(self, x):
        return torch.cat(
            [self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)], dim=1
        )
 
 
class InceptionResnetV1(nn.Module):
    def __init__(self, embedding_dim=512, dropout_prob=0.6):
        super().__init__()
 
        # ---- Stem ----
        self.conv2d_1a = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.conv2d_2a = BasicConv2d(32, 32, kernel_size=3)
        self.conv2d_2b = BasicConv2d(32, 64, kernel_size=3, padding=1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b = BasicConv2d(64, 80, kernel_size=1)
        self.conv2d_4a = BasicConv2d(80, 192, kernel_size=3)
        self.conv2d_4b = BasicConv2d(192, 256, kernel_size=3, stride=2)
 
        # ---- Inception-ResNet-A x5 ----
        self.repeat_1 = nn.Sequential(*[Block35(scale=0.17) for _ in range(5)])
 
        # ---- Reduction-A ----
        self.mixed_6a = Mixed_6a()
 
        # ---- Inception-ResNet-B x10 ----
        self.repeat_2 = nn.Sequential(*[Block17(scale=0.10) for _ in range(10)])
 
        # ---- Reduction-B ----
        self.mixed_7a = Mixed_7a()
 
        # ---- Inception-ResNet-C x5, plus one final block with no activation ----
        self.repeat_3 = nn.Sequential(*[Block8(scale=0.20) for _ in range(5)])
        self.block8 = Block8(no_relu=True)
 
        # ---- Head ----
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_prob)
        self.last_linear = nn.Linear(1792, embedding_dim, bias=False)
        self.last_bn = nn.BatchNorm1d(embedding_dim, eps=1e-3, momentum=0.1, affine=True)
 
    def forward(self, x, normalize=True):
        x = self.conv2d_1a(x)
        x = self.conv2d_2a(x)
        x = self.conv2d_2b(x)
        x = self.maxpool_3a(x)
        x = self.conv2d_3b(x)
        x = self.conv2d_4a(x)
        x = self.conv2d_4b(x)
 
        x = self.repeat_1(x)
        x = self.mixed_6a(x)
        x = self.repeat_2(x)
        x = self.mixed_7a(x)
        x = self.repeat_3(x)
        x = self.block8(x)
 
        x = self.avgpool_1a(x)
        x = self.dropout(x)
        x = x.view(x.shape[0], -1)
        x = self.last_linear(x)
        x = self.last_bn(x)
 
        if normalize:
            x = F.normalize(x, p=2, dim=1)
        return x
 
 
def fixed_image_standardization(image_tensor):
    return (image_tensor - 127.5) / 128.0

