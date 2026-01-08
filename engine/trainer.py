import numpy as np, torch, os, time
from torch.cuda.amp import autocast, GradScaler
from utils.misc import MetricLogger, adjust_lr

class Trainer:
    def __init__(self, model, cfg, train_loader, val_loader):
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.loader = train_loader
        self.val_loader = val_loader
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = GradScaler()
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def run_epoch(self, epoch):
        self.model.train()
        logger = MetricLogger()
        for img, lbl in logger.log_every(self.loader, print_freq=50, header=f"Epoch [{epoch}]"):
            img, lbl = img.to(self.cfg.device), lbl.to(self.cfg.device)
            self.opt.zero_grad()
            with autocast():
                if self.cfg.aux_loss:
                    logits, aux = self.model(img, return_aux=True)
                    ce = self.loss_fn(logits, lbl)
                    rec = torch.nn.functional.mse_loss(aux, self.patchify(img))
                    loss = ce + rec
                else:
                    logits = self.model(img)
                    loss = self.loss_fn(logits, lbl)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.update()
            logger.update(loss=loss.item(), acc=(logits.argmax(1) == lbl).float().mean().item())
        return np.mean(logger.meters['acc'])

    @torch.no_grad()
    def evaluate(self, epoch):
        self.model.eval()
        all_preds, all_labels = [], []
        for img, lbl in self.val_loader:
            img, lbl = img.to(self.cfg.device), lbl.to(self.cfg.device)
            logits = self.model(img)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(lbl.cpu().numpy())
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        acc = (all_preds == all_labels).mean()
        return acc

    def patchify(self, x):
        p = self.cfg.patch_size
        b, c, h, w = x.shape
        x = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, p * p * c)
        return x

    def fit(self):
        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            train_acc = self.run_epoch(epoch)
            val_acc = self.evaluate(epoch)
            adjust_lr(self.opt, epoch, self.cfg)
            print(f"epoch {epoch:03d}  {time.time() - t0:.1f}s  train_acc:{train_acc:.4f}  val_acc:{val_acc:.4f}")
            if val_acc > getattr(self, 'best', 0):
                self.best = val_acc
                torch.save({'model': self.model.state_dict(), 'epoch': epoch, 'acc': val_acc},
                           'checkpoints/best.pth')