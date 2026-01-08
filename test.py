#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键测试脚本
用法：
    # 验证集
    python test.py --cfg configs/mltrmr_base.yaml
    # 单张
    python test.py --cfg configs/mltrmr_base.yaml --single data/my.png
    # 批量目录
    python test.py --cfg configs/mltrmr_base.yaml --dir data/folder
"""
import os, argparse, yaml, numpy as np, torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from models.mltrmr import MLTrMR
from utils.dataloader import DFIDDataset
from engine.evaluator import Evaluator

class Config:
    def __init__(self, dic): self.__dict__.update(dic)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--ckpt', default='checkpoints/best.pth')
    parser.add_argument('--single', type=str, default=None)
    parser.add_argument('--dir', type=str, default=None)
    args = parser.parse_args()

    cfg = Config(yaml.safe_load(open(args.cfg, encoding='utf-8')))
    device = torch.device(cfg.device if hasattr(cfg, 'device') else 'cuda')
    model = MLTrMR(cfg)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt.get('model', ckpt))
    model.to(device).eval()
    print(f'[Test] 加载权重：{args.ckpt}')

    if args.single:
        img = Image.open(args.single).convert('RGB')
        x = transforms.Compose([
            transforms.Resize((cfg.input_size, cfg.input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])(img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x).argmax(1).item()
        names = ['normal', 'mild', 'moderate', 'severe']
        print(f'图片：{args.single}  →  预测：{names[pred]}')
        return

    if args.dir:
        class InferDataset(torch.utils.data.Dataset):
            def __init__(self, root, transform):
                self.root = root
                self.transform = transform
                self.imgs = sorted([os.path.join(root, f) for f in os.listdir(root)
                                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            def __len__(self): return len(self.imgs)
            def __getitem__(self, idx):
                img = Image.open(self.imgs[idx]).convert('RGB')
                return self.transform(img), -1
        transform = transforms.Compose([
            transforms.Resize((cfg.input_size, cfg.input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        dataset = InferDataset(args.dir, transform)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=4, pin_memory=True)
        preds = []
        for x, _ in loader:
            x = x.to(device)
            with torch.no_grad():
                preds.append(model(x).argmax(1).cpu())
        preds = torch.cat(preds).numpy()
        names = ['normal', 'mild', 'moderate', 'severe']
        for p, fname in zip(preds, dataset.imgs):
            print(f'{os.path.basename(fname)}  →  {names[p]}')
        return

    # 默认：验证集评估
    val_loader = DataLoader(
        DFIDDataset(cfg.root, 'val', transforms.Compose([
            transforms.Resize((cfg.input_size, cfg.input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])),
        batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    evaluator = Evaluator(cfg, model, val_loader, device)
    acc, f1, qwkappa, detail = evaluator.run(return_details=True)
    print('\n================ 测试结果 ================')
    print(f'Acc       : {acc:.4f}')
    print(f'Macro-F1  : {f1:.4f}')
    print(f'QW-Kappa  : {qwkappa:.4f}')
    print('每类 F1   :', np.round(detail['each_f1'], 4))
    print('混淆矩阵  :')
    print(detail['confusion'])
    print('==========================================')

if __name__ == '__main__':
    main()