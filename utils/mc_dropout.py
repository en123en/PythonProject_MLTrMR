"""
MC Dropout 和置信度计算工具
"""
import torch
import torch.nn.functional as F
import numpy as np

def mc_dropout_predict(model, x, num_samples=10, return_uncertainty=True):
    """
    MC Dropout 预测，返回预测结果和不确定性
    
    Args:
        model: 模型（需要设置为train模式以启用dropout）
        x: 输入图像 (B, C, H, W)
        num_samples: MC采样次数
        return_uncertainty: 是否返回不确定性
    
    Returns:
        pred: 预测类别 (B,)
        confidence: 置信度 (B,)
        uncertainty: 不确定性（熵）(B,) (可选)
        all_probs: 所有采样的概率 (num_samples, B, num_classes) (可选)
    """
    model.train()  # 启用dropout
    device = next(model.parameters()).device
    
    all_logits = []
    with torch.no_grad():
        for _ in range(num_samples):
            logits = model(x, mc_dropout=True)
            all_logits.append(logits)
    
    all_logits = torch.stack(all_logits)  # (num_samples, B, num_classes)
    all_probs = F.softmax(all_logits, dim=-1)  # (num_samples, B, num_classes)
    
    # 平均概率
    mean_probs = all_probs.mean(dim=0)  # (B, num_classes)
    
    # 预测类别
    pred = mean_probs.argmax(dim=-1)  # (B,)
    
    # 置信度（最大概率）
    confidence = mean_probs.max(dim=-1)[0]  # (B,)
    
    if return_uncertainty:
        # 计算熵作为不确定性度量
        entropy = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=-1)  # (B,)
        return pred.cpu().numpy(), confidence.cpu().numpy(), entropy.cpu().numpy(), all_probs.cpu().numpy()
    else:
        return pred.cpu().numpy(), confidence.cpu().numpy(), None, all_probs.cpu().numpy()


def reject_low_confidence(pred, confidence, threshold=0.7):
    """
    Reject Option: 拒绝低置信度样本
    
    Args:
        pred: 预测类别 (B,)
        confidence: 置信度 (B,)
        threshold: 置信度阈值
    
    Returns:
        accepted_pred: 接受的预测 (B,)
        rejected_mask: 拒绝的样本mask (B,) - True表示被拒绝
    """
    rejected_mask = confidence < threshold
    accepted_pred = pred.copy()
    accepted_pred[rejected_mask] = -1  # 用-1表示拒绝
    return accepted_pred, rejected_mask



