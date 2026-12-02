"""
models.py - the two models compared in the project. Both use the SAME ResNet-18 encoder
code from the baseline repository (resnet3d.py, copied unchanged).

Every model returns (age, left, right), each of shape (batch,).
The baseline returns left = right = None.

Input: (batch, 1, 60, 73, 61) grey-matter maps from prep_openbhb.py. Along axis x (size 60),
indices 0-29 are one hemisphere and 30-59 the other; prep_report.json says which
("low_index_is_right": true means 0-29 = subject's right hemisphere).
"""
import torch
import torch.nn as nn

from resnet3d import resnet18


class Baseline(nn.Module):
    """Barbano et al. supervised L1 model (SupRegResNet): ResNet-18 encoder -> 512 -> Linear -> age."""

    def __init__(self, mean_age=0.0):
        super().__init__()
        self.encoder = resnet18()
        self.fc = nn.Linear(512, 1)
        with torch.no_grad():
            self.fc.bias.fill_(float(mean_age))   # start predictions at the mean training age

    def forward(self, x):
        return self.fc(self.encoder(x)).squeeze(1), None, None


class BiHemi(nn.Module):
    """Bi-Hemispheric model.

    Split the brain at the midline, mirror the low-index half so both halves face the same way,
    pass both through ONE shared ResNet-18 encoder, then
      age   = MLP([f_a + f_b, |f_a - f_b|])        1024 -> 256 (ReLU, dropout 0.3) -> 1
      left  = Linear(512,1)(f_left)                 one head shared by both hemispheres
      right = Linear(512,1)(f_right)
    The fusion is symmetric, so mirroring the whole brain gives the same age and swaps left/right.
    """

    def __init__(self, mean_age=0.0, low_is_right=True, dropout=0.3):
        super().__init__()
        self.low_is_right = bool(low_is_right)
        self.encoder = resnet18()
        self.fuse = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, 1))
        self.hemi = nn.Linear(512, 1)
        with torch.no_grad():
            self.fuse[-1].bias.fill_(float(mean_age))
            self.hemi.bias.fill_(float(mean_age))

    def forward(self, x):
        b, w = x.shape[0], x.shape[2]
        if w % 2:
            raise ValueError(f"x size {w} must be even (use prep_openbhb.py output)")
        h = w // 2
        low = torch.flip(x[:, :, :h], dims=[2])          # mirrored
        high = x[:, :, h:]
        f = self.encoder(torch.cat([low, high], dim=0))  # one pass, shared weights
        f_low, f_high = f[:b], f[b:]
        age = self.fuse(torch.cat([f_low + f_high, (f_low - f_high).abs()], dim=1)).squeeze(1)
        p_low = self.hemi(f_low).squeeze(1)
        p_high = self.hemi(f_high).squeeze(1)
        if self.low_is_right:
            return age, p_high, p_low     # (age, left, right)
        return age, p_low, p_high


def build_model(name, mean_age=0.0, low_is_right=True):
    if name == "baseline":
        return Baseline(mean_age)
    if name == "bihemi":
        return BiHemi(mean_age, low_is_right=low_is_right)
    raise ValueError(f"unknown model {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
