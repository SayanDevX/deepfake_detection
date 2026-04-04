

import torch
import time
import torchvision.models as models

device = "cuda"

# EfficientNet
eff = models.efficientnet_b4(pretrained=True).to(device)
x = torch.randn(32, 3, 224, 224).to(device)
start = time.time()
for _ in range(100):
    _ = eff(x)
print("EfficientNet:", time.time() - start)

# XceptionNet (from timm)
import timm
xcep = timm.create_model("xception", pretrained=True).to(device)
start = time.time()
for _ in range(100):
    _ = xcep(x)
print("XceptionNet:", time.time() - start)