import numpy as np
import torch
from collections import defaultdict, deque
from tqdm import tqdm
import math

# ----------- 1D sin-cos -----------
def get_1d_sincos_pos_embed_from_grid(embed_dim, grid):
    # grid: (H, W)  →  flatten → (H*W,)
    grid = grid.reshape(-1)                                 # (H*W,)
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega                             # (D/2,)
    out = np.einsum('m,d->md', grid, omega)                 # (H*W, D/2)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)       # (H*W, D)

# ----------- 2D sin-cos -----------
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)                      # 返回 (W, H)
    grid = np.stack(grid, axis=0)                           # (2, H, W)
    grid = grid.reshape([2, 1, grid_size, grid_size])       # (2, 1, H, W)
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
    emb = np.concatenate([emb_h, emb_w], axis=1)            # (H*W, D)
    if cls_token:
        emb = np.concatenate([np.zeros((1, embed_dim)), emb], axis=0)   # (H*W+1, D)
    return emb.astype(np.float32)

# ----------- MetricLogger -----------
class MetricLogger:
    def __init__(self, window_size=50):
        self.meters = defaultdict(lambda: deque(maxlen=window_size))

    def update(self, **kwargs):
        for k, v in kwargs.items():
            self.meters[k].append(v)

    def log_every(self, iterable, print_freq=50, header=""):
        iterator = iter(iterable)
        idx = 0
        with tqdm(total=len(iterable), desc=header, ncols=100) as pbar:
            while True:
                try:
                    obj = next(iterator)
                except StopIteration:
                    break
                yield obj
                if idx % print_freq == 0 and idx > 0:
                    msg = {k: f"{np.mean(v):.4f}" for k, v in self.meters.items()}
                    pbar.set_postfix(msg)
                idx += 1
                pbar.update(1)

# ----------- LR schedule -----------
def adjust_lr(optimizer, epoch, cfg):
    if epoch <= cfg.warmup:
        lr = cfg.lr * epoch / cfg.warmup
    else:
        lr = cfg.lr * 0.5 * (1. + math.cos(math.pi * (epoch - cfg.warmup) / (cfg.epochs - cfg.warmup)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr