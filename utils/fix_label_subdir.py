# utils/fix_label_subdir.py
import os, pandas as pd, argparse

def main(root):
    raw = os.path.join(root, 'raw')
    records = []
    for label, name in enumerate(['0_normal', '1_mild', '2_moderate', '3_severe']):
        folder = os.path.join(raw, name)
        if not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                records.append([f'{name}/{f}', label])  # 关键：带子目录
    df = pd.DataFrame(records, columns=['filename', 'label'])
    out = os.path.join(root, 'DFID_label.xlsx')
    df.to_excel(out, index=False)
    print(f'[OK] 共 {len(df)} 张图，标签已保存到 {out}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data/dfid')
    args = parser.parse_args()
    main(args.root)