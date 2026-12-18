"""Fonctions communes pour les TP (données, GPU, visualisations, diffusion)."""
from pathlib import Path
import math
import os
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CHECKPOINTS = ROOT / 'checkpoints'
DATA.mkdir(exist_ok=True)
CHECKPOINTS.mkdir(exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
FULL = os.environ.get('TP_FULL', '0') == '1'


def setup(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision('high')
        print(torch.cuda.get_device_name(), '| CUDA', torch.version.cuda,
              '| VRAM', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), 'GiB')
    print('Périphérique :', DEVICE, '| PyTorch', torch.__version__, '| profil', 'complet' if FULL else 'pédagogique')
    return DEVICE


def image_data(name='FashionMNIST', train=True, signed=False, size=28, limit=None):
    cls = getattr(datasets, name)
    if name == 'FashionMNIST':
        cls.mirrors = ['https://fashion-mnist.s3.eu-central-1.amazonaws.com/',
                       'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    ds = cls(str(DATA), train=train, download=True)
    pixels = ds.data
    labels = torch.as_tensor(ds.targets, dtype=torch.long)
    if limit is not None and limit < len(ds):
        indexes = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42))[:limit]
        pixels, labels = pixels[indexes], labels[indexes]
    pixels = pixels[:, None].float().div_(255)
    if size != 28:
        pixels = F.interpolate(pixels, size=(size, size), mode='bilinear', align_corners=False)
    if signed:
        pixels = pixels.mul_(2).sub_(1)
    return TensorDataset(pixels, labels)


def loader(ds, batch=128, shuffle=True):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0, pin_memory=DEVICE.type == 'cuda')


def grid(images, title='', cols=8, signed=False):
    images = torch.as_tensor(images).detach().cpu()
    if images.ndim == 3:
        images = images[:, None]
    if signed:
        images = (images + 1) / 2
    n = len(images)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(min(cols * 1.25, 12), rows * 1.25), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i < n:
            image = images[i].clamp(0, 1)
            ax.imshow(image[0], cmap='gray', vmin=0, vmax=1) if image.shape[0] == 1 else ax.imshow(image.permute(1, 2, 0))
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def curves(history, title='Évolution des pertes'):
    plt.figure(figsize=(7, 3))
    for name, values in history.items():
        plt.plot(np.arange(1, len(values)+1), values, label=name)
    plt.title(title)
    plt.xlabel('Époque / itération')
    plt.legend()
    plt.grid(alpha=.2)
    plt.show()


def schedule(T=300):
    beta = torch.linspace(1e-4, .02, T, device=DEVICE)
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(0)


def broadcast(a, x):
    return a.reshape(-1, *([1] * (x.ndim - 1)))


def q_sample(x, t, alpha_bar, noise=None):
    a = broadcast(alpha_bar[t], x)
    noise = torch.randn_like(x) if noise is None else noise
    return a.sqrt() * x + (1-a).sqrt() * noise


class TimeEmbedding(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, d*2), nn.SiLU(), nn.Linear(d*2, d))

    def forward(self, t):
        freq = torch.exp(-math.log(10000) * torch.arange(self.d//2, device=t.device)/(self.d//2-1))
        w = t.float()[:, None] * freq
        return self.mlp(torch.cat((w.sin(), w.cos()), -1))


class TimeBlock(nn.Module):
    def __init__(self, i, o, time_dim=64, dims=2):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.conv = conv(i, o, 3, padding=1)
        self.norm = nn.GroupNorm(8, o)
        self.time = nn.Linear(time_dim, o)
        self.out = nn.Sequential(nn.SiLU(), conv(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        self.skip = conv(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, t):
        h = self.norm(self.conv(x))
        h = h + self.time(t).reshape(h.size(0), h.size(1), *([1]*(h.ndim-2)))
        return self.out(h) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, channels=1, base=32, dims=2):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        trans = nn.ConvTranspose2d if dims == 2 else nn.ConvTranspose3d
        self.time = TimeEmbedding()
        self.e1 = TimeBlock(channels, base, dims=dims)
        self.down1 = conv(base, base, 4, 2, 1)
        self.e2 = TimeBlock(base, base*2, dims=dims)
        self.down2 = conv(base*2, base*2, 4, 2, 1)
        self.mid = TimeBlock(base*2, base*4, dims=dims)
        self.up2 = trans(base*4, base*2, 4, 2, 1)
        self.d2 = TimeBlock(base*4, base*2, dims=dims)
        self.up1 = trans(base*2, base, 4, 2, 1)
        self.d1 = TimeBlock(base*2, base, dims=dims)
        self.out = conv(base, channels, 1)

    def forward(self, x, t):
        t = self.time(t)
        s1 = self.e1(x, t)
        s2 = self.e2(self.down1(s1), t)
        m = self.mid(self.down2(s2), t)
        u2 = self.d2(torch.cat((self.up2(m), s2), 1), t)
        return self.out(self.d1(torch.cat((self.up1(u2), s1), 1), t))


def diffusion_loss(model, x, alpha_bar):
    t = torch.randint(len(alpha_bar), (len(x),), device=x.device)
    noise = torch.randn_like(x)
    return F.mse_loss(model(q_sample(x, t, alpha_bar, noise), t), noise)


@torch.no_grad()
def sample_ddpm(model, beta, alpha, alpha_bar, x):
    for t in reversed(range(len(beta))):
        tt = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        noise = torch.randn_like(x) if t else 0
        x = (x-beta[t]/(1-alpha_bar[t]).sqrt()*model(x, tt))/alpha[t].sqrt()+beta[t].sqrt()*noise
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_ddim(model, alpha_bar, x, steps=50, eta=0., clip=True):
    times = torch.linspace(len(alpha_bar)-1, 0, steps).long().unique_consecutive().tolist()
    for t, s in zip(times, times[1:]+[-1]):
        at = alpha_bar[t]
        a_s = alpha_bar[s] if s >= 0 else torch.ones_like(at)
        tt = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        eps = model(x, tt)
        clean = (x-(1-at).sqrt()*eps)/at.sqrt()
        sigma = eta*((1-a_s)/(1-at)*(1-at/a_s)).clamp_min(0).sqrt()
        x = a_s.sqrt()*clean + (1-a_s-sigma.square()).clamp_min(0).sqrt()*eps
        if eta and s >= 0:
            x = x + sigma*torch.randn_like(x)
    return x.clamp(-1, 1) if clip else x


def sync():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()


def slerp(a, b, weight):
    angle = torch.acos(F.cosine_similarity(a.flatten()[None], b.flatten()[None]).clamp(-.999999, .999999))[0]
    return torch.sin((1-weight)*angle)/angle.sin()*a + torch.sin(weight*angle)/angle.sin()*b

