import torch, numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
from tqdm import tqdm

class Evaluator:
    def __init__(self, cfg, model, dataloader, device='cuda'):
        self.model = model.to(device)
        self.loader = dataloader
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def run(self, return_details=False):
        all_preds, all_labels = [], []
        for img, lbl in tqdm(self.loader, desc="Eval", ncols=80):
            img, lbl = img.to(self.device), lbl.to(self.device)
            logits = self.model(img)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(lbl.cpu().numpy())
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        qwkappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
        if not return_details: return acc, f1, qwkappa

        cm = confusion_matrix(all_labels, all_preds)
        each_f1 = f1_score(all_labels, all_preds, average=None)
        return acc, f1, qwkappa, {'confusion': cm, 'each_f1': each_f1}