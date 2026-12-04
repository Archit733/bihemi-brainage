"""
models.py - the two models compared in the project. Both use the SAME ResNet-18 encoder
code from the baseline repository (resnet3d.py, copied unchanged).

Every model returns (age, left, right), each of shape (batch,).
The baseline returns left = right = None.
Models: see MODEL_NAMES (baseline, bihemi, bihemi_xattn and their ResNet-10 versions).

Input: (batch, 1, 60, 73, 61) grey-matter maps from prep_openbhb.py. Along axis x (size 60),
indices 0-29 are one hemisphere and 30-59 the other; prep_report.json says which
("low_index_is_right": true means 0-29 = subject's right hemisphere).
"""
import math

import torch
import torch.nn as nn

from resnet3d import BasicBlock, ResNet, resnet18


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


class BiHemiXAttn(BiHemi):
    """Bi-Hemi + mid-level cross-hemisphere attention.

    Same shared ResNet-18, fusion and heads as BiHemi. After layer2 (at 3 mm input: a 4x10x8 grid of
    128-channel features per hemisphere) every location of one hemisphere attends to all locations of
    the other, with a learned 3D position embedding so that matching regions can be compared. The SAME
    attention weights are used in both directions, so mirroring the brain still gives the same age and
    swaps left/right. A zero-initialised gate makes the model start exactly as plain Bi-Hemi.
    Note: because the hemispheres exchange information, the left/right ages are no longer computed
    from one hemisphere alone.
    """

    def __init__(self, mean_age=0.0, low_is_right=True, dropout=0.3, heads=4, in_shape=(60, 73, 61)):
        super().__init__(mean_age, low_is_right, dropout)
        half = (in_shape[0] // 2,) + tuple(in_shape[1:])
        e = self.encoder
        with torch.no_grad():
            was = e.training
            e.eval()
            z = e.layer2(e.layer1(e.maxpool(e.relu(e.bn1(e.conv1(torch.zeros(1, 1, *half)))))))
            e.train(was)
        c = z.shape[1]
        self.pos = nn.Parameter(torch.randn(1, math.prod(z.shape[2:]), c) * 0.02)
        self.norm = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))

    def exchange(self, a, b):
        ta = a.flatten(2).transpose(1, 2)
        tb = b.flatten(2).transpose(1, 2)
        qa = self.norm(ta + self.pos)
        qb = self.norm(tb + self.pos)
        da, _ = self.attn(qa, qb, qb, need_weights=False)   # hemisphere a looks at b
        db, _ = self.attn(qb, qa, qa, need_weights=False)   # b looks at a (same weights)
        a = a + self.gate * da.transpose(1, 2).reshape(a.shape).to(a.dtype)
        b = b + self.gate * db.transpose(1, 2).reshape(b.shape).to(b.dtype)
        return a, b

    def forward(self, x):
        bsz, w = x.shape[0], x.shape[2]
        if w % 2:
            raise ValueError(f"x size {w} must be even (use prep_openbhb.py output)")
        h = w // 2
        low = torch.flip(x[:, :, :h], dims=[2])
        high = x[:, :, h:]
        e = self.encoder
        z = torch.cat([low, high], dim=0)
        z = e.layer2(e.layer1(e.maxpool(e.relu(e.bn1(e.conv1(z))))))
        za, zb = self.exchange(z[:bsz], z[bsz:])
        z = e.layer4(e.layer3(torch.cat([za, zb], dim=0)))
        f = torch.flatten(e.avgpool(z), 1)
        f_low, f_high = f[:bsz], f[bsz:]
        age = self.fuse(torch.cat([f_low + f_high, (f_low - f_high).abs()], dim=1)).squeeze(1)
        p_low = self.hemi(f_low).squeeze(1)
        p_high = self.hemi(f_high).squeeze(1)
        if self.low_is_right:
            return age, p_high, p_low     # (age, left, right)
        return age, p_low, p_high


class BaselineSmall(Baseline):
    """Baseline with a ResNet-10 encoder (1 residual block per stage). Fairness check for the small model."""

    def __init__(self, mean_age=0.0):
        super().__init__(mean_age)
        self.encoder = ResNet(BasicBlock, [1, 1, 1, 1])


class BiHemiXAttnSmall(BiHemiXAttn):
    """Bi-Hemi + cross-attention with a ResNet-10 encoder: 14.7 M parameters instead of 33.5 M."""

    def __init__(self, mean_age=0.0, low_is_right=True, dropout=0.3, heads=4, in_shape=(60, 73, 61)):
        super().__init__(mean_age, low_is_right, dropout, heads, in_shape)
        self.encoder = ResNet(BasicBlock, [1, 1, 1, 1])     # same layer-2 grid, so the attention block is unchanged


MODELS = {
    "baseline": lambda m, r, s: Baseline(m),
    "bihemi": lambda m, r, s: BiHemi(m, low_is_right=r),
    "bihemi_xattn": lambda m, r, s: BiHemiXAttn(m, low_is_right=r, in_shape=s),
    "baseline_small": lambda m, r, s: BaselineSmall(m),
    "bihemi_xattn_small": lambda m, r, s: BiHemiXAttnSmall(m, low_is_right=r, in_shape=s),
}
MODEL_NAMES = tuple(MODELS)


def build_model(name, mean_age=0.0, low_is_right=True, in_shape=(60, 73, 61)):
    if name not in MODELS:
        raise ValueError(f"unknown model {name}; choose from {MODEL_NAMES}")
    return MODELS[name](mean_age, low_is_right, in_shape)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
