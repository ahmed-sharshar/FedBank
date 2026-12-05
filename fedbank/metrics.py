"""Test metrics of one hospital: accuracy, balanced accuracy (the paper's main metric) and macro AUROC."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import data as D


def auc_score(score, positive):
    """Rank-based ROC AUC (ties averaged) of scores for positives vs negatives; None if a side is empty."""
    score, positive = score.double(), positive.bool()
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = torch.argsort(score)
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.double)
    uniq, inverse, counts = torch.unique(score[order], return_inverse=True, return_counts=True)
    if len(uniq) < len(score):                           # average the ranks of ties
        average = torch.cumsum(counts, 0).double() - (counts.double() - 1) / 2
        ranks[order] = average[inverse]
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro_auroc(probs, labels, classes):
    """Binary: AUC of p(class 1). Multi-class: mean one-vs-rest AUC over the classes present in the test set."""
    if classes == 2:
        v = auc_score(probs[:, 1], labels == 1)
        return None if v is None else 100.0 * v
    values = [v for v in (auc_score(probs[:, c], labels == c) for c in range(classes)) if v is not None]
    return 100.0 * sum(values) / len(values) if values else None


@torch.no_grad()
def evaluate(model, stream, hospital, cfg, device):
    """{"accuracy", "balanced_accuracy", "auroc"} (in %) of the hospital's model on its test images."""
    model.eval()
    preds, labels, probs = [], [], []
    for x, y in D.test_loader(stream, hospital, cfg):
        logits = model(x.to(device, non_blocking=True))
        preds.append(logits.argmax(1).cpu()); labels.append(y.long())
        probs.append(F.softmax(logits.double(), 1).cpu())
    p, y = torch.cat(preds), torch.cat(labels)
    recalls = [float((p[y == c] == c).float().mean()) for c in range(hospital.num_classes) if (y == c).any()]
    return dict(accuracy=100.0 * float((p == y).sum()) / len(y), balanced_accuracy=100.0 * sum(recalls) / len(recalls),
                auroc=macro_auroc(torch.cat(probs), y, hospital.num_classes))
