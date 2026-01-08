import argparse, yaml, os
from engine.trainer import Trainer
from models.mltrmr import MLTrMR
from utils.dataloader import build_dfid_loader

class Config:
    def __init__(self, dic): self.__dict__.update(dic)

def main(args):
    cfg = Config(yaml.safe_load(open(args.cfg, encoding='utf-8')))
    train_loader = build_dfid_loader(cfg, mode='train')
    val_loader   = build_dfid_loader(cfg, mode='val')
    model = MLTrMR(cfg)
    trainer = Trainer(model, cfg, train_loader, val_loader)
    trainer.fit()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='configs/mltrmr_base.yaml')
    main(parser.parse_args())