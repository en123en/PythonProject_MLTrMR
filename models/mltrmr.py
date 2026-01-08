import torch, random, numpy as np
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed, Mlp
from models.latent_embedder import LatentEmbedder
from models.lt_block import LTBlock
from utils.misc import get_2d_sincos_pos_embed

class MLTrMR(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(img_size=cfg.input_size, patch_size=cfg.patch_size,
                                      in_chans=cfg.in_channels, embed_dim=cfg.embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, cfg.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.latent_embedder = LatentEmbedder(cfg.latent_backbone, cfg.latent_pretrained,
                                              cfg.latent_freeze, cfg.embed_dim)
        self.encoder = nn.ModuleList([LTBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.encoder_num_layer)])
        self.decoder = nn.ModuleList([LTBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.decoder_num_layer)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)
        self.aux_head = nn.Linear(cfg.embed_dim, cfg.patch_size ** 2 * cfg.in_channels) if cfg.aux_loss else None
        self._init_weights()

    def _init_weights(self):
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** .5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))

    def random_masking(self, x, mask_ratio):
        B, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.zeros([B, L], device=x.device)
        mask[:, len_keep:] = 1
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def forward_encoder(self, x, latent, mask_ratio):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:]
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        if mask_ratio > 0 and self.training:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            mask, ids_restore = None, None
        x = torch.cat([cls_tokens, x], dim=1)
        for blk in self.encoder:
            x = blk(x, latent)
        return x, mask, ids_restore

    def forward_decoder(self, x, mask, ids_restore, latent):
        if mask is not None:
            mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1] + 1, 1)
            x_ = torch.cat([x[:, 1:], mask_tokens], dim=1)
            x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))
            x = torch.cat([x[:, :1], x_], dim=1)
        for blk in self.decoder:
            x = blk(x, latent)
        logits = self.head(self.norm(x[:, 0]))
        if self.aux_head and self.training:
            aux = self.aux_head(self.norm(x[:, 1:]))
            return logits, aux
        return logits

    def forward(self, x, return_aux=False):
        mask_ratio = random.uniform(self.cfg.mask_ratio_down, self.cfg.mask_ratio_up) if self.cfg.random_mask_ratio and self.training else 0.0
        latent = self.latent_embedder(x)
        enc, mask, ids = self.forward_encoder(x, latent, mask_ratio)
        out = self.forward_decoder(enc, mask, ids, latent)
        if return_aux and self.aux_head:
            return out
        return out
