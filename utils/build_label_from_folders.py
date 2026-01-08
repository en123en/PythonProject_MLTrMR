# utils/build_label_from_folders.py
import os, pandas as pd, argparse

def main(root):
    raw = os.path.join(root, 'raw')
    assert os.path.isdir(raw), f'未找到 {raw}'
    records = []
    for label, name in enumerate(['0_normal', '1_mild', '2_moderate', '3_severe']):
        folder = os.path.join(raw, name)
        if not os.path.isdir(folder):
            print(f'[Warn] 跳过缺失文件夹 {folder}')
            continue
        for f in os.listdir(folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                # 记录相对路径（去掉类别前缀，便于后续统一处理）
                records.append([f, label])
    df = pd.DataFrame(records, columns=['filename', 'label'])
    out_file = os.path.join(root, 'DFID_label.xlsx')
    df.to_excel(out_file, index=False)
    print(f'[OK] 已生成 {out_file} ，共 {len(df)} 张图')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data/dfid', help='数据集根目录')
    args = parser.parse_args()
    main(args.root)