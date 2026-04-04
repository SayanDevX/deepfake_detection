
import torch
import torch.nn as nn
import timm
from huggingface_hub import hf_hub_download

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class XceptionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model('xception', pretrained=False, num_classes=0)
        self.backbone = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(base.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_model():
    model = XceptionDetector()

    ckpt_path = hf_hub_download(
        "huzaifanasirrr/faceforge-detector",
        "detector_best.pth"
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)

    remapped = {
        ("backbone." + k[len("xception."):]) if k.startswith("xception.") else k: v
        for k, v in state.items()
    }

    model.load_state_dict(remapped, strict=False)
    model.eval().to(DEVICE).half()

    return model

