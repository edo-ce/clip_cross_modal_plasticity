"""Training module for Cross-Modal Visual Entailment Model"""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
from tqdm import tqdm

from ..models.entailment_model import CrossModalEntailmentModel
from ..utils.metrics import AverageMeter


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute accuracy from logits and labels"""
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


def create_optimizer(
    model: CrossModalEntailmentModel,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    momentum: float = 0.9,
    betas: Tuple[float, float] = (0.9, 0.999)
) -> optim.Optimizer:
    """Create optimizer for trainable parameters"""
    params = model.get_trainable_parameters()
    
    if optimizer_name.lower() == "adamw":
        return optim.AdamW(params, lr=learning_rate, betas=betas, weight_decay=weight_decay)
    elif optimizer_name.lower() == "sgd":
        return optim.SGD(params, lr=learning_rate, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    elif optimizer_name.lower() == "adam":
        return optim.Adam(params, lr=learning_rate, betas=betas, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = "cosine",
    epochs: int = 10,
    warmup_epochs: int = 1,
    steps_per_epoch: int = 100
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """Create learning rate scheduler"""
    if scheduler_name.lower() == "none":
        return None
    
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    
    if scheduler_name.lower() == "cosine":
        if warmup_epochs > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
            cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
            return SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])
        else:
            return CosineAnnealingLR(optimizer, T_max=total_steps)
    
    return None


def train_entailment_epoch(
    model: CrossModalEntailmentModel,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
    max_grad_norm: Optional[float] = 1.0
) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    criterion = nn.CrossEntropyLoss()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc="Training")
    
    for batch in pbar:
        images = batch['images'].to(device)
        hypotheses = batch['hypotheses']
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        logits, _ = model(images, hypotheses)
        loss = criterion(logits, labels)
        
        loss.backward()
        
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.get_trainable_parameters(), max_grad_norm)
        
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        acc = compute_accuracy(logits, labels)
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))
        
        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}", "acc": f"{acc_meter.avg:.4f}"})
    
    return {"loss": loss_meter.avg, "accuracy": acc_meter.avg}


def evaluate_entailment_model(
    model: CrossModalEntailmentModel,
    dataloader: DataLoader,
    device: str,
    compute_per_label: bool = False
) -> Dict[str, float]:
    """Evaluate entailment model on a dataset"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    label_correct = {0: 0, 1: 0, 2: 0}
    label_total = {0: 0, 1: 0, 2: 0}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['images'].to(device)
            hypotheses = batch['hypotheses']
            labels = batch['labels'].to(device)
            
            logits, _ = model(images, hypotheses)
            loss = criterion(logits, labels)
            
            acc = compute_accuracy(logits, labels)
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))
            
            if compute_per_label:
                preds = logits.argmax(dim=-1)
                for i in range(3):
                    mask = labels == i
                    label_correct[i] += (preds[mask] == labels[mask]).sum().item()
                    label_total[i] += mask.sum().item()
    
    results = {"loss": loss_meter.avg, "accuracy": acc_meter.avg}
    
    if compute_per_label:
        label_names = ['entailment', 'neutral', 'contradiction']
        for i, name in enumerate(label_names):
            results[f"accuracy_{name}"] = label_correct[i] / label_total[i] if label_total[i] > 0 else 0.0
    
    return results


def evaluate_vision_only(
    model: CrossModalEntailmentModel,
    dataloader: DataLoader,
    device: str
) -> Dict[str, float]:
    """Evaluate model using only vision features"""
    model.eval()
    acc_meter = AverageMeter()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Vision-only eval"):
            images = batch['images'].to(device)
            hypotheses = batch['hypotheses']
            labels = batch['labels'].to(device)
            
            logits, _ = model.forward_vision_only(images, hypotheses)
            
            acc = compute_accuracy(logits, labels)
            acc_meter.update(acc, images.size(0))
    
    return {"accuracy": acc_meter.avg}


def run_text_contribution_analysis(
    model: CrossModalEntailmentModel,
    dataloader: DataLoader,
    device: str,
    num_samples: int = 2000,
    logger=None
) -> Dict[str, float]:
    """Analyze hypothesis contribution to model predictions"""
    import numpy as np
    from scipy.stats import spearmanr
    from scipy.spatial.distance import pdist, squareform
    import torch.nn.functional as F
    
    model.eval()
    
    full_correct = 0
    vision_mean_baseline_correct = 0
    vision_zero_baseline_correct = 0
    hypothesis_only_correct = 0
    total = 0
    
    label_names = ['entailment', 'neutral', 'contradiction']
    per_label_full = {i: 0 for i in range(3)}
    per_label_vision_mean = {i: 0 for i in range(3)}
    per_label_vision_zero = {i: 0 for i in range(3)}
    per_label_total = {i: 0 for i in range(3)}
    
    all_vision_features = []
    all_fused_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Text contribution analysis"):
            if total >= num_samples:
                break
            
            images = batch['images'].to(device)
            hypotheses = batch['hypotheses']
            labels = batch['labels'].to(device)
            batch_size = images.size(0)
            
            logits_full, fused = model(images, hypotheses)
            preds_full = logits_full.argmax(dim=-1)
            full_correct += (preds_full == labels).sum().item()
            
            logits_vision_mean, _ = model.forward_vision_only(images, hypotheses, use_mean_baseline=True)
            preds_vision_mean = logits_vision_mean.argmax(dim=-1)
            vision_mean_baseline_correct += (preds_vision_mean == labels).sum().item()
            
            logits_vision_zero, _ = model.forward_vision_only(images, hypotheses, use_mean_baseline=False)
            preds_vision_zero = logits_vision_zero.argmax(dim=-1)
            vision_zero_baseline_correct += (preds_vision_zero == labels).sum().item()
            
            logits_hyp, _ = model.forward_hypothesis_only(images, hypotheses)
            preds_hyp = logits_hyp.argmax(dim=-1)
            hypothesis_only_correct += (preds_hyp == labels).sum().item()
            
            vision_features = model.encode_vision(images)
            all_vision_features.append(F.normalize(vision_features, dim=-1).cpu())
            all_fused_features.append(F.normalize(fused, dim=-1).cpu())
            all_labels.append(labels.cpu())
            
            for i in range(3):
                mask = labels == i
                per_label_full[i] += (preds_full[mask] == labels[mask]).sum().item()
                per_label_vision_mean[i] += (preds_vision_mean[mask] == labels[mask]).sum().item()
                per_label_vision_zero[i] += (preds_vision_zero[mask] == labels[mask]).sum().item()
                per_label_total[i] += mask.sum().item()
            
            total += batch_size
    
    full_acc = full_correct / total if total > 0 else 0
    vision_mean_acc = vision_mean_baseline_correct / total if total > 0 else 0
    vision_zero_acc = vision_zero_baseline_correct / total if total > 0 else 0
    hyp_acc = hypothesis_only_correct / total if total > 0 else 0
    
    vision_features_all = torch.cat(all_vision_features, dim=0).numpy()
    fused_features_all = torch.cat(all_fused_features, dim=0).numpy()
    labels_all = torch.cat(all_labels, dim=0).numpy()
    
    unique_classes = np.unique(labels_all)
    n_classes = len(unique_classes)
    
    rsa_correlation = float('nan')
    vision_spread = 0.0
    fused_spread = 0.0
    
    if n_classes >= 2:
        vision_prototypes = np.zeros((n_classes, vision_features_all.shape[1]))
        fused_prototypes = np.zeros((n_classes, fused_features_all.shape[1]))
        
        for i, class_idx in enumerate(unique_classes):
            mask = labels_all == class_idx
            vision_prototypes[i] = vision_features_all[mask].mean(axis=0)
            fused_prototypes[i] = fused_features_all[mask].mean(axis=0)
        
        vision_var = np.var(vision_prototypes)
        fused_var = np.var(fused_prototypes)
        
        if vision_var >= 1e-10 and fused_var >= 1e-10:
            try:
                rdm_vision = squareform(pdist(vision_prototypes, metric='correlation'))
                rdm_fused = squareform(pdist(fused_prototypes, metric='correlation'))
                
                upper_tri_idx = np.triu_indices(n_classes, k=1)
                rdm_vision_flat = rdm_vision[upper_tri_idx]
                rdm_fused_flat = rdm_fused[upper_tri_idx]
                
                vision_spread = float(rdm_vision_flat.mean()) if len(rdm_vision_flat) > 0 else 0.0
                fused_spread = float(rdm_fused_flat.mean()) if len(rdm_fused_flat) > 0 else 0.0
                
                if np.std(rdm_vision_flat) >= 1e-10 and np.std(rdm_fused_flat) >= 1e-10:
                    rsa_correlation, _ = spearmanr(rdm_vision_flat, rdm_fused_flat)
                    rsa_correlation = float(rsa_correlation) if not np.isnan(rsa_correlation) else float('nan')
            except (ValueError, FloatingPointError) as e:
                logging.debug(f"RSA computation skipped: {e}")
    
    metrics = {
        "full_model_accuracy": full_acc,
        "vision_only_accuracy_mean_baseline": vision_mean_acc,
        "text_contribution_mean_baseline": full_acc - vision_mean_acc,
        "vision_only_accuracy_zero_baseline": vision_zero_acc,
        "text_contribution_zero_baseline": full_acc - vision_zero_acc,
        "vision_only_accuracy": vision_mean_acc,
        "text_contribution_delta": full_acc - vision_mean_acc,
        "text_contribution_ratio": (full_acc - vision_mean_acc) / (full_acc + 1e-10),
        "hypothesis_only_accuracy": hyp_acc,
        "rsa_vision_fused": rsa_correlation,
        "vision_spread": vision_spread,
        "fused_spread": fused_spread,
        "num_samples": total,
        "samples_entailment": per_label_total[0],
        "samples_neutral": per_label_total[1],
        "samples_contradiction": per_label_total[2],
    }
    
    for i, name in enumerate(label_names):
        if per_label_total[i] > 0:
            full_label_acc = per_label_full[i] / per_label_total[i]
            vision_label_acc = per_label_vision_mean[i] / per_label_total[i]
            metrics[f"text_contribution_{name}"] = full_label_acc - vision_label_acc
    
    if logger:
        logger.info("=== Text Contribution Analysis ===")
        logger.info(f"  Full Model Accuracy:           {full_acc:.4f}")
        logger.info(f"  Vision-Only (mean baseline):   {vision_mean_acc:.4f}")
        logger.info(f"  Vision-Only (zero baseline):   {vision_zero_acc:.4f}")
        logger.info(f"  Hypothesis-Only Accuracy:      {hyp_acc:.4f}")
        logger.info(f"  Text Contribution (mean):      {full_acc - vision_mean_acc:.4f}")
        logger.info(f"  RSA (vision vs fused):         {rsa_correlation:.4f}")
    
    return metrics


def train_entailment_model(
    model: CrossModalEntailmentModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    optimizer_name: str = "adamw",
    scheduler_name: str = "cosine",
    warmup_epochs: int = 1,
    max_grad_norm: float = 1.0,
    device: str = "cuda",
    logger=None,
    checkpoint_path: Optional[str] = None,
    stage_name: str = "training",
    early_stopping_patience: int = 0,
    early_stopping_min_delta: float = 0.001
) -> Tuple[CrossModalEntailmentModel, Dict]:
    """Train the cross-modal entailment model"""
    model = model.to(device)
    
    optimizer = create_optimizer(model, optimizer_name, learning_rate, weight_decay)
    scheduler = create_scheduler(optimizer, scheduler_name, epochs, warmup_epochs, len(train_loader))
    
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    best_acc = 0.0
    epochs_without_improvement = 0
    early_stopped = False
    final_epoch = epochs
    
    for epoch in range(epochs):
        if logger:
            logger.info(f"[{stage_name.upper()}] Epoch {epoch + 1}/{epochs}")
        
        train_metrics = train_entailment_epoch(model, train_loader, optimizer, device, scheduler, max_grad_norm)
        val_metrics = evaluate_entailment_model(model, val_loader, device)
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        
        if logger:
            logger.info(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
            logger.info(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        improved = val_metrics["accuracy"] > best_acc + early_stopping_min_delta
        
        if val_metrics["accuracy"] > best_acc and checkpoint_path:
            best_acc = val_metrics["accuracy"]
            model.save_checkpoint(checkpoint_path, extra_info={"epoch": epoch, "best_accuracy": best_acc, "stage": stage_name})
            if logger:
                logger.info(f"  Saved best model with accuracy: {best_acc:.4f}")
        
        if early_stopping_patience > 0:
            if improved:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if logger:
                    logger.info(f"  No improvement for {epochs_without_improvement}/{early_stopping_patience} epochs")
                
                if epochs_without_improvement >= early_stopping_patience:
                    if logger:
                        logger.info(f"  Early stopping triggered at epoch {epoch + 1}")
                    early_stopped = True
                    final_epoch = epoch + 1
                    break
    
    if checkpoint_path and best_acc > 0:
        try:
            model.load_checkpoint(checkpoint_path, device=device)
            if logger:
                logger.info(f"  Loaded best model with accuracy: {best_acc:.4f}")
        except Exception as e:
            if logger:
                logger.warning(f"  Could not load best checkpoint: {e}")
    
    history["best_accuracy"] = best_acc
    history["early_stopped"] = early_stopped
    history["final_epoch"] = final_epoch
    history["total_epochs"] = epochs
    
    return model, history
