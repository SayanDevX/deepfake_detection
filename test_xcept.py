# test_xcept.py
import torch, timm, time, numpy as np
import torch.nn as nn

DEVICE = torch.device("cuda")
torch.set_grad_enabled(False)

class XceptionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model('xception', pretrained=False, num_classes=0)
        self.backbone = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(base.num_features, 512),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2),
        )
    def forward(self, x): return self.classifier(self.backbone(x))

model = XceptionDetector().half().eval().to(DEVICE)

# Warmup
dummy = torch.randn(64, 3, 299, 299).half().to(DEVICE)
for _ in range(3):
    model(dummy)

# Benchmark
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    model(dummy)
torch.cuda.synchronize()
elapsed = (time.perf_counter() - t0) / 10 * 1000
print(f"XceptionNet 64 images fp16: {elapsed:.1f}ms per batch")