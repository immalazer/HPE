"""HPE conditional image-adaptive 3D LUT model and Stage A loss."""
import torch
from torch import nn
import torch.nn.functional as F

N = 17   # LUT grid points per axis

def identity_lut(n=N):
    a = torch.linspace(0, 1, n)
    b, g, r = torch.meshgrid(a, a, a, indexing="ij")
    return torch.stack([r, g, b])                       # (3, B, G, R)

def apply_lut(x, lut):
    """x: (B,3,H,W) in [0,1]; lut: (B,3,N,N,N). Trilinear lookup."""
    grid = x.permute(0, 2, 3, 1)[:, None] * 2 - 1       # last axis (r,g,b) = grid_sample (x,y,z)
    return F.grid_sample(lut, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, :, 0]

def block(i, o, norm=True):
    layers = [nn.Conv2d(i, o, 3, 2, 1), nn.LeakyReLU(.2)]
    if norm: layers.append(nn.InstanceNorm2d(o, affine=True))
    return layers

class HPENet(nn.Module):
    def __init__(self, n_learned=7, blend="softmax", norm=True):
        """blend: "softmax" = positive weights summing to 1 over identity + learned LUTs;
        "residual" = identity + any weighted sum of learned offsets. norm: instance norm in the encoder."""
        super().__init__()
        self.blend = blend
        self.encoder = nn.Sequential(*block(3, 16, norm), *block(16, 32, norm), *block(32, 64, norm),
                                     *block(64, 128, norm), *block(128, 128, norm=False), nn.Dropout(.5), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(128 + 6, 128), nn.LeakyReLU(.2), nn.Linear(128, n_learned + (blend == "softmax")))
        self.register_buffer("identity", identity_lut())
        # small distinct offsets, so the learned LUTs do not all move together
        offsets = .02 * torch.randn(n_learned, 3, 1, 1, 1)
        base = identity_lut().repeat(n_learned, 1, 1, 1, 1) if blend == "softmax" else torch.zeros(n_learned, 3, N, N, N)
        self.luts = nn.Parameter(base + offsets)
        if blend == "residual":
            nn.init.constant_(self.mlp[-1].bias, 1 / n_learned)

    def combined_lut(self, x, p):
        small = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
        w = self.mlp(torch.cat([self.encoder(small), p], 1))
        with torch.autocast(x.device.type, enabled=False):   # autocast would return half precision
            if self.blend == "softmax":
                bank = torch.cat([self.identity[None], self.luts])
                return torch.einsum("bk,kcxyz->bcxyz", w.float().softmax(1), bank.float())
            return self.identity + torch.einsum("bk,kcxyz->bcxyz", w.float(), self.luts.float())

    def forward(self, x, p, context=None):
        """context: what the encoder looks at. Must show the whole photo; defaults to x."""
        lut = self.combined_lut(x if context is None else context, p)
        with torch.autocast(x.device.type, enabled=False):   # lookup stays in FP32
            return apply_lut(x.float(), lut)

def ssim(a, b, win=11):
    mean = lambda t: F.avg_pool2d(t, win, 1)
    ma, mb = mean(a), mean(b)
    va, vb, cov = mean(a * a) - ma * ma, mean(b * b) - mb * mb, mean(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))).mean()

def smoothness(luts):
    """Squared second differences; zero for the identity LUT."""
    return sum(torch.diff(luts, n=2, dim=d).pow(2).sum() for d in (2, 3, 4)) / len(luts)

def stage_a_loss(model, pred, target, w_ssim=.2, w_lut=1e-4):
    charbonnier = torch.sqrt((pred - target) ** 2 + 1e-6).mean()
    return charbonnier + w_ssim * (1 - ssim(pred, target)) + w_lut * smoothness(model.luts)
