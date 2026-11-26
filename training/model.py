"""Road segmentation network: ImageNet ResNet-18 encoder with a U-Net decoder.

The exported graph takes raw BGR pixels (0..255, NCHW float32) and returns one
road logit per input pixel. Normalisation and the BGR channel order are built
into the network, so the car only resizes the camera frame before inference.
Only Conv, BatchNorm, ReLU, MaxPool, Add, Concat and ConvTranspose are used,
which TensorRT 7/8 and the OpenCV DNN importer on JetPack 4 both support.
"""

import torch
from torch import nn

INPUT_WIDTH, INPUT_HEIGHT = 192, 144
IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB = (0.229, 0.224, 0.225)


def conv_bn(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.fuse = nn.Sequential(conv_bn(cout + cskip, cout), conv_bn(cout, cout))

    def forward(self, x, skip):
        return self.fuse(torch.cat([self.up(x), skip], dim=1))


class RoadNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        # Raw BGR 0..255 -> ImageNet-normalised BGR, as a fixed 1x1 convolution.
        self.normalise = nn.Conv2d(3, 3, 1)
        mean_bgr = IMAGENET_MEAN_RGB[::-1]
        std_bgr = IMAGENET_STD_RGB[::-1]
        with torch.no_grad():
            self.normalise.weight.zero_()
            for c in range(3):
                self.normalise.weight[c, c, 0, 0] = 1.0 / (255.0 * std_bgr[c])
                self.normalise.bias[c] = -mean_bgr[c] / std_bgr[c]
            # The pretrained stem expects RGB; reorder its input channels to BGR.
            resnet.conv1.weight.copy_(resnet.conv1.weight[:, [2, 1, 0]].clone())
        self.normalise.requires_grad_(False)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)   # /2, 64
        self.pool = resnet.maxpool                                           # /4
        self.layer1 = resnet.layer1                                          # /4, 64
        self.layer2 = resnet.layer2                                          # /8, 128
        self.layer3 = resnet.layer3                                          # /16, 256
        self.up2 = Up(256, 128, 128)
        self.up1 = Up(128, 64, 64)
        self.up0 = Up(64, 64, 48)
        self.head = nn.Sequential(nn.ConvTranspose2d(48, 24, 2, stride=2),
                                  conv_bn(24, 24), nn.Conv2d(24, 1, 1))

    def encoder_parameters(self):
        for module in (self.stem, self.layer1, self.layer2, self.layer3):
            yield from module.parameters()

    def forward(self, bgr):
        x = self.normalise(bgr)
        s2 = self.stem(x)
        s4 = self.layer1(self.pool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        x = self.up2(s16, s8)
        x = self.up1(x, s4)
        x = self.up0(x, s2)
        return self.head(x)
