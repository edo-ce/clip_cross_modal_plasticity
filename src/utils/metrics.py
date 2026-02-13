"""Evaluation metrics and utilities for experiments"""

import random
import numpy as np
import torch


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 accuracy from logits and labels"""
    predictions = logits.argmax(dim=-1)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    return correct / total if total > 0 else 0.0


def compute_topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 5) -> float:
    """Compute top-k accuracy from logits and labels"""
    _, topk_preds = logits.topk(k, dim=-1)
    correct = topk_preds.eq(labels.view(-1, 1)).any(dim=-1).sum().item()
    total = labels.size(0)
    return correct / total if total > 0 else 0.0


class AverageMeter:
    """Computes and stores running average"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
