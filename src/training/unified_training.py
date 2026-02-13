"""Training module for Cross-Modal Integration Model"""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from ..models.unified_model import CrossModalIntegrationModel
from ..utils.metrics import compute_accuracy, AverageMeter


def create_optimizer(
    model: CrossModalIntegrationModel,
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


def train_epoch(
    model: CrossModalIntegrationModel,
    dataloader: DataLoader,
    text_prototypes: torch.Tensor,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
    max_grad_norm: Optional[float] = 1.0
) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    attn_to_correct_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc="Training")
    
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        logits, attn_weights, _ = model(images, text_prototypes)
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
        
        if attn_weights is not None:
            attn = attn_weights.squeeze(1)
            batch_size = labels.size(0)
            for i in range(batch_size):
                if labels[i] < attn.shape[1]:
                    attn_to_correct_meter.update(attn[i, labels[i]].item(), 1)
        
        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}", "acc": f"{acc_meter.avg:.4f}"})
    
    return {
        "loss": loss_meter.avg,
        "accuracy": acc_meter.avg,
        "attention_to_correct": attn_to_correct_meter.avg if attn_to_correct_meter.count > 0 else 0
    }


def evaluate_model(
    model: CrossModalIntegrationModel,
    dataloader: DataLoader,
    text_prototypes: torch.Tensor,
    criterion: nn.Module,
    device: str,
    label_offset: int = 0
) -> Dict[str, float]:
    """Evaluate model on a dataset"""
    model.eval()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    attn_to_correct_meter = AverageMeter()
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device) + label_offset
            
            logits, attn_weights, _ = model(images, text_prototypes)
            
            valid_mask = labels < logits.shape[1]
            if valid_mask.any():
                loss = criterion(logits[valid_mask], labels[valid_mask])
                loss_meter.update(loss.item(), valid_mask.sum().item())
            
            acc = compute_accuracy(logits, labels)
            acc_meter.update(acc, images.size(0))
            
            if attn_weights is not None:
                attn = attn_weights.squeeze(1)
                batch_size = labels.size(0)
                for i in range(batch_size):
                    if labels[i] < attn.shape[1]:
                        attn_to_correct_meter.update(attn[i, labels[i]].item(), 1)
    
    return {
        "loss": loss_meter.avg if loss_meter.count > 0 else 0,
        "accuracy": acc_meter.avg,
        "attention_to_correct": attn_to_correct_meter.avg if attn_to_correct_meter.count > 0 else 0
    }


def train_unified_model(
    model: CrossModalIntegrationModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    text_prototypes: torch.Tensor,
    epochs: int = 15,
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
) -> Tuple[CrossModalIntegrationModel, Dict]:
    """Train the unified cross-modal integration model"""
    model = model.to(device)
    text_prototypes = text_prototypes.to(device)
    criterion = nn.CrossEntropyLoss()
    
    optimizer = create_optimizer(model, optimizer_name, learning_rate, weight_decay)
    scheduler = create_scheduler(optimizer, scheduler_name, epochs, warmup_epochs, len(train_loader))
    
    history = {
        "train_loss": [], "train_acc": [], "train_attn": [],
        "val_loss": [], "val_acc": [], "val_attn": []
    }
    
    best_acc = 0.0
    epochs_without_improvement = 0
    early_stopped = False
    final_epoch = epochs
    
    for epoch in range(epochs):
        if logger:
            logger.info(f"[{stage_name.upper()}] Epoch {epoch + 1}/{epochs}")
        
        train_metrics = train_epoch(
            model, train_loader, text_prototypes, optimizer, criterion, device, scheduler, max_grad_norm
        )
        
        val_metrics = evaluate_model(model, val_loader, text_prototypes, criterion, device)
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["train_attn"].append(train_metrics["attention_to_correct"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_attn"].append(val_metrics["attention_to_correct"])
        
        if logger:
            logger.info(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
            logger.info(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        improved = val_metrics["accuracy"] > best_acc + early_stopping_min_delta
        
        if improved and checkpoint_path:
            best_acc = val_metrics["accuracy"]
            model.save_checkpoint(checkpoint_path, extra_info={"epoch": epoch, "best_accuracy": best_acc, "stage": stage_name})
            if logger:
                logger.info(f"  Saved best model with accuracy: {best_acc:.4f}")
        elif val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
        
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


def run_text_contribution_analysis(
    model: CrossModalIntegrationModel,
    dataloader: DataLoader,
    text_prototypes: torch.Tensor,
    device: str = "cuda",
    num_samples: int = 1000,
    logger=None
) -> Dict[str, float]:
    """Analyze text encoder contribution to model predictions"""
    import numpy as np
    from scipy.stats import spearmanr
    from scipy.spatial.distance import pdist, squareform
    import torch.nn.functional as F
    
    model.eval()
    text_prototypes = text_prototypes.to(device)
    
    full_correct = 0
    vision_only_correct = 0
    total = 0
    
    attn_to_correct = []
    attn_entropies = []
    
    all_vision_features = []
    all_fused_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Text contribution analysis"):
            if total >= num_samples:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            batch_size = images.size(0)
            
            logits_full, attn_weights, fused = model(images, text_prototypes)
            preds_full = logits_full.argmax(dim=-1)
            full_correct += (preds_full == labels).sum().item()
            
            logits_vision = model.forward_vision_only(images, text_prototypes, use_mean_baseline=False)
            preds_vision = logits_vision.argmax(dim=-1)
            vision_only_correct += (preds_vision == labels).sum().item()
            
            vision_features = model.encode_vision(images)
            all_vision_features.append(F.normalize(vision_features, dim=-1).cpu())
            all_fused_features.append(F.normalize(fused, dim=-1).cpu())
            all_labels.append(labels.cpu())
            
            if attn_weights is not None:
                attn = attn_weights.squeeze(1)
                
                for i in range(batch_size):
                    if labels[i] < attn.shape[1]:
                        attn_to_correct.append(attn[i, labels[i]].item())
                
                entropy = -(attn * torch.log(attn + 1e-10)).sum(dim=-1)
                attn_entropies.extend(entropy.cpu().tolist())
            
            total += batch_size
    
    full_acc = full_correct / total if total > 0 else 0
    vision_only_acc = vision_only_correct / total if total > 0 else 0
    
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
    
    text_contribution = full_acc - vision_only_acc
    text_ratio = text_contribution / (full_acc + 1e-10)
    
    metrics = {
        "full_model_accuracy": full_acc,
        "vision_only_accuracy": vision_only_acc,
        "text_contribution_delta": text_contribution,
        "text_contribution_ratio": text_ratio,
        "rsa_vision_fused": rsa_correlation,
        "vision_spread": vision_spread,
        "fused_spread": fused_spread,
        "attention_to_correct": sum(attn_to_correct) / len(attn_to_correct) if attn_to_correct else 0,
        "attention_entropy": sum(attn_entropies) / len(attn_entropies) if attn_entropies else 0,
        "num_samples": total
    }
    
    if logger:
        logger.info("=== Text Contribution Analysis ===")
        logger.info(f"  Full Model Accuracy:      {full_acc:.4f}")
        logger.info(f"  Vision-Only Accuracy:     {vision_only_acc:.4f}")
        logger.info(f"  Text Contribution:        {text_contribution:.4f} ({text_ratio * 100:.1f}%)")
        logger.info(f"  RSA (vision vs fused):    {rsa_correlation:.4f}")
    
    return metrics
