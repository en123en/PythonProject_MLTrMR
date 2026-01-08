#!/usr/bin/env python3
import os, cv2, random, argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from skimage.exposure import adjust_gamma

TARGET_SIZE = 512
CLAHE_CLIP  = 2.0
CLAHE_TILE  = 8
GAMMA       = 1.2

def clahe_gamma(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    img = adjust_gamma(img, gamma=GAMMA)
    return img

def main(args):
    root = args.root
    raw_dir = os.path.join(root, "raw")
    assert os.path.isdir(raw_dir), f"请先放置原始图到 {raw_dir}"
    df = pd.read_excel(os.path.join(root, "DFID_label.xlsx"), engine='openpyxl')
    df['path'] = df['filename']
    train_df, val_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['label'])
    for split in ['train', 'val']:
        os.makedirs(os.path.join(root, split), exist_ok=True)
        df_split = train_df if split == 'train' else val_df
        for _, row in tqdm(df_split.iterrows(), total=len(df_split), desc=f"Processing {split}"):
            src = os.path.join(raw_dir, row.filename)
            img = cv2.imread(src)
            if img is None:
                print(f"[Warn] 无法读取 {src}，跳过"); continue
            img = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_LINEAR)
            img = clahe_gamma(img)
            dst = os.path.join(root, split, os.path.basename(row.filename))
            cv2.imwrite(dst, img)
        df_split[['filename', 'label']].to_csv(os.path.join(root, f"{split}.txt"), sep=' ', index=False, header=False)
    print("================ 划分完成 ================")
    print(pd.crosstab(df['label'], columns='count'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data/dfid')
    main(parser.parse_args())