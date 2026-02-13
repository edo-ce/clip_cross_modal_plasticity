"""Attention head importance computation for vision encoders"""

import torch
import numpy as np
from tqdm import tqdm
from typing import Optional


def compute_head_importance_classification(
    model,
    dataloader,
    text_prototypes: torch.Tensor,
    device: str = "cuda",
    num_samples: int = 1000,
    logger=None
) -> dict:
    """Compute head importance for classification models using ablation"""
    if logger:
        logger.info("Computing attention head importance (ablation-based)...")
    
    model.eval()
    text_prototypes = text_prototypes.to(device)
    
    num_layers = model.num_layers
    num_heads = model.num_vision_heads
    
    model.clear_lesions()
    baseline_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Baseline accuracy"):
            if total_samples >= num_samples:
                break
            images = images.to(device)
            labels = labels.to(device)
            
            logits = model(images, text_prototypes)
            if isinstance(logits, tuple):
                logits = logits[0]
            preds = logits.argmax(dim=-1)
            baseline_correct += (preds == labels).sum().item()
            total_samples += images.size(0)
    
    if total_samples == 0:
        raise ValueError("No samples processed for baseline accuracy calculation. Check dataloader.")
    
    baseline_accuracy = baseline_correct / total_samples
    if logger:
        logger.info(f"Baseline accuracy: {baseline_accuracy:.4f}")
    
    importance_scores = {}
    all_heads = [(layer_idx, head_idx) 
                 for layer_idx in range(num_layers) 
                 for head_idx in range(num_heads)]
    
    for layer_idx, head_idx in tqdm(all_heads, desc="Computing head importance"):
        model.clear_lesions()
        model.lesion_heads([(f"layer_{layer_idx}", head_idx)])
        
        correct = 0
        samples = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                if samples >= num_samples:
                    break
                images = images.to(device)
                labels = labels.to(device)
                
                logits = model(images, text_prototypes)
                if isinstance(logits, tuple):
                    logits = logits[0]
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                samples += images.size(0)
        
        if samples == 0:
            if logger:
                logger.warning(f"No samples processed for head ({layer_idx}, {head_idx}), skipping")
            continue
        
        ablated_accuracy = correct / samples
        importance = baseline_accuracy - ablated_accuracy
        importance_scores[(f"layer_{layer_idx}", head_idx)] = max(0, importance)
    
    model.clear_lesions()
    
    max_importance = max(importance_scores.values()) if importance_scores else 1
    if max_importance > 0:
        for key in importance_scores:
            importance_scores[key] /= max_importance
    
    if logger:
        importances = list(importance_scores.values())
        logger.info(f"Computed importance for {len(importance_scores)} heads")
        logger.info(f"Importance range: [{min(importances):.4f}, {max(importances):.4f}]")
        logger.info(f"Mean importance: {np.mean(importances):.4f}")
        
        sorted_heads = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        logger.info("Top 10 most important heads:")
        for head, imp in sorted_heads[:10]:
            logger.info(f"  {head}: {imp:.4f}")
    
    return importance_scores


def compute_head_importance_entailment(
    model,
    dataloader,
    device: str = "cuda",
    num_samples: int = 1000,
    logger=None
) -> dict:
    """Compute head importance for entailment models using ablation"""
    if logger:
        logger.info("Computing attention head importance (ablation-based)...")
    
    model.eval()
    
    num_layers = model.num_layers
    num_heads = model.num_vision_heads
    
    model.clear_lesions()
    baseline_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Baseline accuracy"):
            if total_samples >= num_samples:
                break
            images = batch['images'].to(device)
            hypotheses = batch['hypotheses']
            labels = batch['labels'].to(device)
            
            logits, _ = model(images, hypotheses)
            preds = logits.argmax(dim=-1)
            baseline_correct += (preds == labels).sum().item()
            total_samples += images.size(0)
    
    if total_samples == 0:
        raise ValueError("No samples processed for baseline accuracy calculation. Check dataloader.")
    
    baseline_accuracy = baseline_correct / total_samples
    if logger:
        logger.info(f"Baseline accuracy: {baseline_accuracy:.4f}")
    
    importance_scores = {}
    all_heads = [(layer_idx, head_idx) 
                 for layer_idx in range(num_layers) 
                 for head_idx in range(num_heads)]
    
    for layer_idx, head_idx in tqdm(all_heads, desc="Computing head importance"):
        model.clear_lesions()
        model.lesion_heads([(f"layer_{layer_idx}", head_idx)])
        
        correct = 0
        samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if samples >= num_samples:
                    break
                images = batch['images'].to(device)
                hypotheses = batch['hypotheses']
                labels = batch['labels'].to(device)
                
                logits, _ = model(images, hypotheses)
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                samples += images.size(0)
        
        if samples == 0:
            if logger:
                logger.warning(f"No samples processed for head ({layer_idx}, {head_idx}), skipping")
            continue
        
        ablated_accuracy = correct / samples
        importance = baseline_accuracy - ablated_accuracy
        importance_scores[(f"layer_{layer_idx}", head_idx)] = max(0, importance)
    
    model.clear_lesions()
    
    max_importance = max(importance_scores.values()) if importance_scores else 1
    if max_importance > 0:
        for key in importance_scores:
            importance_scores[key] /= max_importance
    
    if logger:
        importances = list(importance_scores.values())
        logger.info(f"Computed importance for {len(importance_scores)} heads")
        logger.info(f"Importance range: [{min(importances):.4f}, {max(importances):.4f}]")
        logger.info(f"Mean importance: {np.mean(importances):.4f}")
        
        sorted_heads = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        logger.info("Top 10 most important heads:")
        for head, imp in sorted_heads[:10]:
            logger.info(f"  {head}: {imp:.4f}")
    
    return importance_scores


def get_heads_to_lesion(
    importance_scores: dict,
    percentage: float,
    strategy: str = "top_k"
) -> list:
    """Select heads to lesion based on importance scores"""
    sorted_heads = sorted(
        importance_scores.items(),
        key=lambda x: x[1],
        reverse=(strategy == "top_k")
    )
    
    total_heads = len(importance_scores)
    k = max(1, int(total_heads * percentage))
    
    return [head for head, _ in sorted_heads[:k]]
