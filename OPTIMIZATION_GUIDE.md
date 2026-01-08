# 模型优化功能使用指南

本文档介绍已实现的优化功能及其使用方法。

## 1. 多通道输入支持（RGB + 近红外/荧光）

### 功能说明
模型现在支持6通道输入：RGB（3通道）+ 近红外/荧光（3通道）

### 使用方法

#### 1.1 准备数据
- RGB图像：放在 `data/dfid/train/` 或 `data/dfid/val/`
- 近红外/荧光图像：放在单独的目录（如 `data/dfid/nir/`）

#### 1.2 配置文件
使用 `configs/mltrmr_6ch.yaml` 或修改现有配置：
```yaml
in_channels: 6  # 从3改为6
nir_dir: data/dfid/nir  # 近红外/荧光图像目录
```

#### 1.3 训练
```bash
python train.py --cfg configs/mltrmr_6ch.yaml
```

## 2. MC Dropout 和置信度计算

### 功能说明
使用 Monte Carlo Dropout 进行不确定性估计，提供预测置信度。

### 使用方法

#### 2.1 配置
在配置文件中设置：
```yaml
mc_dropout_rate: 0.1  # Dropout概率
mc_samples: 10        # MC采样次数
```

#### 2.2 推理时使用MC Dropout
```python
from utils.mc_dropout import mc_dropout_predict

pred, confidence, uncertainty, all_probs = mc_dropout_predict(
    model, img_tensor, num_samples=10, return_uncertainty=True
)
```

#### 2.3 批量推理
```bash
python test.py --dir data/dfid/test --mc_dropout --mc_samples 10
```

## 3. Reject Option（拒绝低置信度样本）

### 功能说明
对于置信度低于阈值的样本，拒绝预测并转交人工处理。

### 使用方法

#### 3.1 配置阈值
```yaml
reject_threshold: 0.7  # 置信度阈值，低于此值将被拒绝
```

#### 3.2 在代码中使用
```python
from utils.mc_dropout import reject_low_confidence

accepted_pred, rejected_mask = reject_low_confidence(
    pred, confidence, threshold=0.7
)
```

#### 3.3 批量推理时自动应用
```bash
python test.py --dir data/dfid/test --reject_threshold 0.7
```

输出CSV文件中，`is_rejected=True` 的样本需要人工处理。

## 4. 半自动标注（批量推理生成伪标签）

### 功能说明
使用当前模型对未标注数据进行批量推理，生成伪标签文件，医生只需修正边界。

### 使用方法

#### 4.1 批量推理生成伪标签
```bash
python test.py --dir data/dfid/unlabeled \
               --ckpt checkpoints/best.pth \
               --output inference_results.csv \
               --save_pseudo_labels \
               --mc_dropout \
               --reject_threshold 0.7
```

#### 4.2 输出文件
- `inference_results.csv`: 详细推理结果（包含置信度、不确定性等）
- `inference_results_pseudo_labels.txt`: 伪标签文件，格式：
  ```
  train/image1.png 0
  train/image2.png 1
  ...
  ```

#### 4.3 医生修正
医生可以基于伪标签文件进行修正：
1. 打开 `inference_results_pseudo_labels.txt`
2. 修正错误的标签
3. 将修正后的文件用于下一轮训练

## 5. test.py 完整使用示例

### 5.1 基本用法
```bash
# 使用MC Dropout进行批量推理
python test.py --dir data/dfid/test \
               --ckpt checkpoints/best.pth \
               --output results.csv
```

### 5.2 完整参数示例
```bash
python test.py \
    --dir data/dfid/test \              # 图像目录
    --cfg configs/mltrmr_6ch.yaml \      # 配置文件（6通道）
    --ckpt checkpoints/best.pth \       # 模型检查点
    --output inference_results.csv \    # 输出CSV文件
    --mc_dropout \                      # 使用MC Dropout
    --mc_samples 20 \                   # MC采样20次
    --reject_threshold 0.7 \           # 拒绝阈值0.7
    --save_pseudo_labels                # 保存伪标签
```

### 5.3 不使用MC Dropout
```bash
python test.py --dir data/dfid/test --no_mc_dropout
```

## 6. 输出结果说明

### 6.1 CSV文件字段
- `image_path`: 图像路径
- `predicted_class`: 预测类别（-1表示被拒绝）
- `predicted_class_name`: 预测类别名称（REJECTED表示被拒绝）
- `confidence`: 置信度（0-1）
- `uncertainty`: 不确定性（熵值，仅MC Dropout时）
- `is_rejected`: 是否被拒绝（True/False）

### 6.2 统计信息
运行后会显示：
- 总样本数
- 接受/拒绝的样本数
- 平均置信度
- 平均不确定性
- 预测类别分布

## 7. 配置文件说明

### 7.1 mltrmr_base.yaml（3通道）
- `in_channels: 3` - RGB输入
- 其他参数保持不变

### 7.2 mltrmr_6ch.yaml（6通道）
- `in_channels: 6` - RGB + 近红外/荧光
- `nir_dir: null` - 近红外图像目录
- `mc_dropout_rate: 0.1` - MC Dropout概率
- `mc_samples: 10` - MC采样次数
- `reject_threshold: 0.7` - 拒绝阈值

## 8. 注意事项

1. **6通道输入**：如果近红外图像不存在，将使用RGB图像的灰度版本作为占位符
2. **MC Dropout**：推理时需要模型处于train模式（代码中已自动处理）
3. **Reject Option**：被拒绝的样本预测类别为-1，需要人工处理
4. **伪标签**：生成的伪标签文件可以直接用于训练，但建议医生先修正

## 9. 工作流程建议

1. **初始训练**：使用3通道RGB图像训练基础模型
2. **数据增强**：收集近红外/荧光图像，使用6通道配置重新训练
3. **批量推理**：使用MC Dropout对未标注数据进行推理
4. **质量控制**：使用Reject Option筛选低置信度样本
5. **半自动标注**：生成伪标签，医生修正后用于下一轮训练
6. **迭代优化**：重复步骤3-5，逐步提升模型性能



