#!/usr/bin/env python3
"""Cross-Modal Plasticity Experiment for classification tasks."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import json
import hydra
from omegaconf import DictConfig, OmegaConf
from datetime import datetime

from src.models.unified_model import CrossModalIntegrationModel
from src.data.datasets import (
    get_class_names, get_dataloaders_with_val, get_dataset_info, SUPPORTED_DATASETS
)
from src.training.unified_training import (
    train_unified_model, run_text_contribution_analysis
)
from src.utils.logging import setup_logger
from src.utils.metrics import set_seed
from src.analysis.interpretability import (
    InterpretabilityAnalyzer, compare_stages, track_recovery_dynamics, run_text_contribution_proof
)
from src.analysis.head_importance import (
    compute_head_importance_classification as compute_head_importance, get_heads_to_lesion
)


def evaluate_with_metrics(model, dataloader, text_prototypes, device="cuda", logger=None):
    """Evaluate model accuracy."""
    model.eval()
    text_prototypes = text_prototypes.to(device)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            logits, _, _ = model(images, text_prototypes)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    
    if logger:
        logger.info(f"  Accuracy: {accuracy:.4f}")
    
    return {
        'accuracy': accuracy,
        'num_samples': total
    }


def run_lesion_recovery_cycle(
    model, baseline_state_dict, train_loader, val_loader, test_loader,
    text_prototypes, importance_scores, lesion_percentage, cfg, device,
    checkpoint_dir, results_dir, class_names, logger, run_interpretability=False
):
    """Run lesion + recovery cycle for a given lesion percentage."""
    model.load_trainable_state_dict(baseline_state_dict)
    model.clear_lesions()
    
    early_stopping_patience = cfg.training.get("early_stopping_patience", 0)
    early_stopping_min_delta = cfg.training.get("early_stopping_min_delta", 0.001)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"LESION {lesion_percentage*100:.0f}%: Applying lesions")
    logger.info("=" * 70)
    
    # Select and apply lesions
    heads_to_lesion = get_heads_to_lesion(
        importance_scores, lesion_percentage, cfg.lesion.strategy
    )
    logger.info(f"Lesioning {len(heads_to_lesion)} heads ({lesion_percentage*100:.0f}%)")
    
    model.lesion_heads(heads_to_lesion)
    lesion_status = model.get_lesion_status()
    logger.info(f"Lesion status: {lesion_status['lesioned_count']}/{lesion_status['total_heads']} heads")
    
    # Evaluate lesioned model
    logger.info("\nLesioned Evaluation (no retraining):")
    lesion_results = evaluate_with_metrics(
        model, test_loader, text_prototypes, device, logger
    )
    
    # Text contribution after lesion
    logger.info("\nLesioned Text Contribution:")
    lesion_contribution = run_text_contribution_analysis(
        model, test_loader, text_prototypes, device,
        num_samples=2000, logger=logger
    )
    
    lesion_interp_results = None
    if run_interpretability:
        logger.info(f"Running interpretability analysis for LESIONED ({lesion_percentage*100:.0f}%)...")
        interp_dir = f"{results_dir}/interpretability"
        analyzer = InterpretabilityAnalyzer(model, class_names, device)
        lesion_interp_results = analyzer.run_full_analysis(
            test_loader, text_prototypes, f'lesioned_{int(lesion_percentage*100)}', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
    
    logger.info(f"\n{'='*70}")
    logger.info(f"LESION {lesion_percentage*100:.0f}%: Recovery Training")
    logger.info("=" * 70)
    logger.info("Continuing training the SAME model with lesioned vision")
    
    recovery_checkpoint = f"{checkpoint_dir}/recovered_model_lesion{int(lesion_percentage*100)}.pt"
    
    model, recovery_history = train_unified_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        text_prototypes=text_prototypes,
        epochs=cfg.training.recovery_epochs,
        learning_rate=cfg.training.learning_rate * 0.1,
        weight_decay=cfg.training.weight_decay,
        optimizer_name=cfg.training.optimizer,
        device=device,
        logger=logger,
        checkpoint_path=recovery_checkpoint,
        stage_name=f"recovery_{int(lesion_percentage*100)}%",
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta
    )
    
    if recovery_history.get("early_stopped", False):
        logger.info(f"Recovery training early stopped at epoch {recovery_history['final_epoch']}/{recovery_history['total_epochs']}")
    
    # Evaluate recovered model
    logger.info("\nRecovery Evaluation:")
    recovery_results = evaluate_with_metrics(
        model, test_loader, text_prototypes, device, logger
    )
    
    # Text contribution after recovery
    logger.info("\nRecovery Text Contribution:")
    recovery_contribution = run_text_contribution_analysis(
        model, test_loader, text_prototypes, device,
        num_samples=2000, logger=logger
    )
    
    recovery_interp_results = None
    text_proof_results = None
    if run_interpretability:
        logger.info(f"Running interpretability analysis for RECOVERED ({lesion_percentage*100:.0f}%)...")
        interp_dir = f"{results_dir}/interpretability"
        analyzer = InterpretabilityAnalyzer(model, class_names, device)
        recovery_interp_results = analyzer.run_full_analysis(
            test_loader, text_prototypes, f'recovered_{int(lesion_percentage*100)}', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
        
        if cfg.interpretability.get('run_recovery_dynamics', True):
            track_recovery_dynamics(recovery_history, interp_dir)
        
        if cfg.interpretability.get('run_text_proof', True):
            baseline_per_class = None
            recovered_per_class = recovery_interp_results.get('per_class', {}).get('per_class', None)
            text_proof_results = run_text_contribution_proof(
                model=model,
                test_loader=test_loader,
                text_prototypes=text_prototypes,
                class_names=class_names,
                baseline_per_class=baseline_per_class,
                recovered_per_class=recovered_per_class,
                output_dir=interp_dir,
                device=device,
                stage=f'recovered_{int(lesion_percentage*100)}'
            )
    
    return {
        'lesion_percentage': lesion_percentage,
        'lesion_results': lesion_results,
        'lesion_contribution': lesion_contribution,
        'lesion_interp_results': lesion_interp_results,
        'recovery_results': recovery_results,
        'recovery_contribution': recovery_contribution,
        'recovery_history': recovery_history,
        'recovery_interp_results': recovery_interp_results,
        'text_proof_results': text_proof_results
    }


def _create_multi_lesion_visualization(
    all_results, baseline_accuracy, baseline_text_delta, baseline_text_relative,
    output_dir, logger
):
    """Create visualization comparing all lesion percentages."""
    import matplotlib.pyplot as plt
    
    lesion_pcts = [r['lesion_percentage'] * 100 for r in all_results]
    
    # Extract metrics
    acc_lesioned = [r['accuracy_lesioned'] for r in all_results]
    acc_recovered = [r['accuracy_recovered'] for r in all_results]
    recovery_pct_of_baseline = [r.get('recovery_pct_of_baseline', r['accuracy_recovered']/baseline_accuracy if baseline_accuracy > 0 else 0) for r in all_results]
    text_delta_recovered = [r['text_delta_recovered'] for r in all_results]
    text_relative_recovered = [r['text_relative_recovered'] for r in all_results]
    vision_only_recovered = [r['vision_only_recovered'] for r in all_results]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Accuracy across lesion levels
    ax1 = axes[0, 0]
    ax1.axhline(y=baseline_accuracy, color='green', linestyle='--', linewidth=2, label=f'Baseline ({baseline_accuracy:.1%})')
    ax1.plot(lesion_pcts, acc_lesioned, 'ro-', linewidth=2, markersize=8, label='Lesioned')
    ax1.plot(lesion_pcts, acc_recovered, 'bs-', linewidth=2, markersize=8, label='Recovered')
    ax1.fill_between(lesion_pcts, acc_lesioned, acc_recovered, alpha=0.3, color='blue', label='Recovery')
    ax1.set_xlabel('Lesion Percentage (%)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy vs Lesion Severity')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # 2. Recovery as % of baseline
    ax2 = axes[0, 1]
    pct_values = [r * 100 for r in recovery_pct_of_baseline]
    colors = ['green' if r > 50 else 'orange' if r > 25 else 'red' for r in pct_values]
    bars = ax2.bar(lesion_pcts, pct_values, color=colors, edgecolor='black', width=8)
    ax2.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Baseline (100%)')
    ax2.axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='50% of baseline')
    ax2.set_xlabel('Lesion Percentage (%)')
    ax2.set_ylabel('% of Baseline Accuracy Restored')
    ax2.set_title('Recovery as Percentage of Baseline')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    for bar, val in zip(bars, pct_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', fontsize=10)
    
    # 3. Text contribution (absolute)
    ax3 = axes[1, 0]
    ax3.axhline(y=baseline_text_delta, color='green', linestyle='--', linewidth=2, 
                label=f'Baseline ({baseline_text_delta:.2%})')
    ax3.plot(lesion_pcts, text_delta_recovered, 'g^-', linewidth=2, markersize=10, 
             label='After Recovery')
    ax3.fill_between(lesion_pcts, baseline_text_delta, text_delta_recovered, alpha=0.3, color='green')
    ax3.set_xlabel('Lesion Percentage (%)')
    ax3.set_ylabel('Text Contribution (Full - Vision-Only)')
    ax3.set_title('Text Contribution vs Lesion Severity')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Vision vs Text breakdown for recovered models
    ax4 = axes[1, 1]
    x = np.arange(len(lesion_pcts))
    width = 0.35
    ax4.bar(x - width/2, vision_only_recovered, width, label='Vision-Only', color='coral')
    ax4.bar(x + width/2, text_delta_recovered, width, label='Text Contribution', color='steelblue')
    ax4.set_xlabel('Lesion Percentage')
    ax4.set_ylabel('Accuracy Component')
    ax4.set_title('Vision vs Text Contribution After Recovery')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'{p:.0f}%' for p in lesion_pcts])
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Add total accuracy labels
    for i, (v, t) in enumerate(zip(vision_only_recovered, text_delta_recovered)):
        ax4.text(i, v + t + 0.02, f'{v+t:.1%}', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/multi_lesion_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Multi-lesion comparison visualization saved to {output_dir}/multi_lesion_comparison.png")
    
    # Log summary table
    logger.info("\nMulti-Lesion Summary:")
    logger.info(f"{'Lesion':<10} {'Lesioned':<12} {'Recovered':<12} {'% of Base':<12} {'Text Delta':<12} {'Text %':<10}")
    logger.info("-" * 68)
    for r in all_results:
        pct = r['lesion_percentage'] * 100
        pct_of_base = r.get('recovery_pct_of_baseline', r['accuracy_recovered']/baseline_accuracy if baseline_accuracy > 0 else 0)
        logger.info(f"{pct:>6.0f}%    {r['accuracy_lesioned']:.4f}       {r['accuracy_recovered']:.4f}       "
                   f"{pct_of_base:.1%}        {r['text_delta_recovered']:.4f}       {r['text_relative_recovered']:.1%}")


def run_unified_plasticity_experiment(cfg: DictConfig):
    """Run the unified cross-modal plasticity experiment."""
    dataset = cfg.data.dataset
    seed = cfg.training.seed
    device = cfg.training.device if torch.cuda.is_available() else "cpu"
    
    lesion_config = cfg.lesion.get("percentages", cfg.lesion.get("percentage", 0.25))
    if isinstance(lesion_config, (int, float)):
        lesion_percentages = [lesion_config]
    else:
        lesion_percentages = list(lesion_config)
    
    baseline_checkpoint_path = cfg.get("checkpoint", {}).get("baseline_path", None)
    
    output_dir = cfg.paths.output_dir
    checkpoint_dir = cfg.paths.checkpoint_dir
    results_dir = cfg.paths.results_dir
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    logger = setup_logger("unified_plasticity", log_dir=output_dir)
    set_seed(seed)
    
    logger.info("=" * 70)
    logger.info("UNIFIED CROSS-MODAL PLASTICITY EXPERIMENT")
    logger.info("=" * 70)
    logger.info(f"Dataset: {dataset}")
    logger.info(f"Lesion percentages: {[f'{p*100:.0f}%' for p in lesion_percentages]}")
    logger.info(f"Device: {device}")
    
    if baseline_checkpoint_path:
        logger.info(f"Baseline checkpoint: {baseline_checkpoint_path}")
    else:
        logger.info("Baseline checkpoint: None (will train from scratch)")
    
    head_importance_checkpoint = cfg.get("checkpoint", {}).get("head_importance_path", None)
    if head_importance_checkpoint:
        logger.info(f"Head importance: {head_importance_checkpoint}")
    else:
        logger.info("Head importance: None (will compute from scratch)")
    
    es_patience = cfg.training.get("early_stopping_patience", 0)
    es_min_delta = cfg.training.get("early_stopping_min_delta", 0.001)
    if es_patience > 0:
        logger.info(f"Early stopping: patience={es_patience}, min_delta={es_min_delta}")
    else:
        logger.info("Early stopping: disabled")
    logger.info("=" * 70)
    
    
    if dataset.lower() not in SUPPORTED_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {SUPPORTED_DATASETS}")
    
    data_dir = cfg.data.get("data_dir", "./data")
    dataset_info = get_dataset_info(dataset)
    class_names = get_class_names(dataset, data_dir=data_dir)
    num_classes = len(class_names)
    
    logger.info(f"\nDataset: {dataset_info['name']}")
    logger.info(f"  Classes: {num_classes}")
    logger.info(f"  Native resolution: {dataset_info['native_resolution']}")
    logger.info(f"  Description: {dataset_info['description']}")
    logger.info(f"  Sample classes: {class_names[:5]}...")
    
    val_ratio = cfg.data.get("val_ratio", 0.1)
    train_loader, val_loader, test_loader = get_dataloaders_with_val(
        dataset=dataset,
        data_dir=data_dir,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        clip_model_name=cfg.model.name,
        val_ratio=val_ratio,
        seed=seed
    )
    logger.info(f"Data split: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    
    logger.info("\n" + "=" * 70)
    logger.info("CREATING MODEL")
    logger.info("=" * 70)
    
    text_injection_mode = cfg.model.get("text_injection_mode", "attention")
    attention_temperature = cfg.model.get("attention_temperature", 0.1)
    
    model = CrossModalIntegrationModel(
        clip_model_name=cfg.model.name,
        num_classes=num_classes,
        fusion_hidden_dim=cfg.model.fusion_hidden_dim,
        dropout=cfg.model.dropout,
        device=device,
        text_injection_mode=text_injection_mode,
        attention_temperature=attention_temperature
    )
    
    logger.info(f"Text injection mode: {text_injection_mode}")
    
    text_prototypes = model.compute_text_prototypes(class_names)
    logger.info(f"Computed text prototypes for {num_classes} classes")
    
    param_counts = model.count_parameters()
    logger.info(f"\nModel parameters (text_injection_mode={text_injection_mode}):")
    logger.info(f"  Fusion MLP: {param_counts['fusion_mlp']:,}")
    logger.info(f"  Temperature: {param_counts['temperature']} (learnable)")
    logger.info(f"  Total trainable: {param_counts['total_trainable']:,}")
    logger.info(f"  CLIP (frozen): {param_counts['clip_frozen']:,}")
    
    logger.info("\n" + "=" * 70)
    logger.info("BASELINE TRAINING")
    logger.info("=" * 70)
    
    baseline_history = {}
    
    if baseline_checkpoint_path and os.path.exists(baseline_checkpoint_path):
        logger.info(f"Loading baseline from checkpoint: {baseline_checkpoint_path}")
        checkpoint_info = model.load_checkpoint(baseline_checkpoint_path, device=device)
        logger.info(f"Loaded checkpoint from epoch {checkpoint_info.get('epoch', 'unknown')}")
        logger.info(f"Checkpoint accuracy: {checkpoint_info.get('best_accuracy', 'unknown')}")
        baseline_history = {
            'early_stopped': False,
            'final_epoch': checkpoint_info.get('epoch', 0),
            'total_epochs': checkpoint_info.get('epoch', 0),
            'loaded_from_checkpoint': True
        }
    else:
        if baseline_checkpoint_path:
            logger.info(f"Checkpoint not found at {baseline_checkpoint_path}, training from scratch")
        else:
            logger.info("Training baseline model from scratch")
        
        early_stopping_patience = cfg.training.get("early_stopping_patience", 0)
        early_stopping_min_delta = cfg.training.get("early_stopping_min_delta", 0.001)
        
        model, baseline_history = train_unified_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            text_prototypes=text_prototypes,
            epochs=cfg.training.baseline_epochs,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            optimizer_name=cfg.training.optimizer,
            device=device,
            logger=logger,
            checkpoint_path=f"{checkpoint_dir}/baseline_model.pt",
            stage_name="baseline",
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta
        )
        
        if baseline_history.get("early_stopped", False):
            logger.info(f"Baseline training early stopped at epoch {baseline_history['final_epoch']}/{baseline_history['total_epochs']}")
    
    # Evaluate baseline
    logger.info("\nBaseline Evaluation:")
    baseline_results = evaluate_with_metrics(
        model, test_loader, text_prototypes, device, logger
    )
    
    # Text contribution analysis
    logger.info("\nBaseline Text Contribution:")
    baseline_contribution = run_text_contribution_analysis(
        model, test_loader, text_prototypes, device,
        num_samples=2000, logger=logger
    )
    
    # Interpretability analysis for baseline
    interp_results = {}
    baseline_text_proof = None
    if cfg.get('interpretability', {}).get('enabled', False):
        logger.info("\n" + "-" * 70)
        logger.info("Running interpretability analysis for BASELINE...")
        logger.info("-" * 70)
        
        interp_dir = f"{results_dir}/interpretability"
        os.makedirs(interp_dir, exist_ok=True)
        
        analyzer = InterpretabilityAnalyzer(model, class_names, device)
        interp_results['baseline'] = analyzer.run_full_analysis(
            test_loader, text_prototypes, 'baseline', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
        
        # Text contribution proof for baseline
        if cfg.interpretability.get('run_text_proof', True):
            baseline_text_proof = run_text_contribution_proof(
                model=model,
                test_loader=test_loader,
                text_prototypes=text_prototypes,
                class_names=class_names,
                baseline_per_class=None,
                recovered_per_class=None,
                output_dir=interp_dir,
                device=device,
                stage='baseline'
            )
    
    baseline_state_dict = model.get_trainable_state_dict()
    
    logger.info("\n" + "=" * 70)
    logger.info("HEAD IMPORTANCE ANALYSIS")
    logger.info("=" * 70)
    
    head_importance_path = cfg.get('checkpoint', {}).get('head_importance_path', None)
    importance_path = f"{results_dir}/head_importance.json"
    
    if head_importance_path and os.path.exists(head_importance_path):
        logger.info(f"Loading head importance from: {head_importance_path}")
        with open(head_importance_path, 'r') as f:
            importance_data = json.load(f)
        
        importance_scores = {}
        for key, value in importance_data.items():
            if key.startswith("("):
                parts = key.strip("()").replace("'", "").split(", ")
                layer_name = parts[0]
                head_idx = int(parts[1])
                importance_scores[(layer_name, head_idx)] = value
            else:
                importance_scores[key] = value
        
        logger.info(f"Loaded importance scores for {len(importance_scores)} heads")
        
        sorted_heads = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        logger.info("Top 5 most important heads:")
        for head, imp in sorted_heads[:5]:
            logger.info(f"  {head}: {imp:.4f}")
    else:
        logger.info("Computing head importance (ablation-based)...")
        importance_scores = compute_head_importance(
            model, test_loader, text_prototypes,
            device, num_samples=cfg.analyze.num_samples, logger=logger
        )
        
        os.makedirs(os.path.dirname(importance_path), exist_ok=True)
        with open(importance_path, 'w') as f:
            json.dump({str(k): v for k, v in importance_scores.items()}, f, indent=2)
        logger.info(f"Saved head importance to: {importance_path}")
    
    all_lesion_results = []
    run_interp = cfg.get('interpretability', {}).get('enabled', False)
    run_interp_all = cfg.get('interpretability', {}).get('run_for_all_lesions', False)
    
    for i, lesion_pct in enumerate(lesion_percentages):
        run_interp_this_cycle = run_interp and (run_interp_all or i == 0)
        
        cycle_results = run_lesion_recovery_cycle(
            model=model,
            baseline_state_dict=baseline_state_dict,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            text_prototypes=text_prototypes,
            importance_scores=importance_scores,
            lesion_percentage=lesion_pct,
            cfg=cfg,
            device=device,
            checkpoint_dir=checkpoint_dir,
            results_dir=results_dir,
            class_names=class_names,
            logger=logger,
            run_interpretability=run_interp_this_cycle
        )
        all_lesion_results.append(cycle_results)
        
        if run_interp_this_cycle and cycle_results.get('lesion_interp_results'):
            interp_results[f'lesioned_{int(lesion_pct*100)}'] = cycle_results['lesion_interp_results']
            interp_results[f'recovered_{int(lesion_pct*100)}'] = cycle_results['recovery_interp_results']
    
    logger.info("\n" + "=" * 70)
    logger.info("FINAL ANALYSIS")
    logger.info("=" * 70)
    
    acc_baseline = baseline_results['accuracy']
    text_delta_baseline = baseline_contribution['text_contribution_delta']
    text_rel_baseline = text_delta_baseline / acc_baseline if acc_baseline > 0 else 0
    
    logger.info(f"\nBaseline Accuracy: {acc_baseline:.4f}")
    logger.info(f"Baseline Text Contribution: {text_delta_baseline:.4f} ({text_rel_baseline:.1%})")
    
    logger.info("\n" + "-" * 70)
    logger.info("COMPARISON ACROSS LESION PERCENTAGES:")
    logger.info("-" * 70)
    logger.info(f"{'Lesion %':<12} {'Lesioned':<12} {'Recovered':<12} {'% of Base':<12} {'Text Delta':<12}")
    logger.info("-" * 70)
    
    all_final_results = []
    
    for cycle in all_lesion_results:
        lesion_pct = cycle['lesion_percentage']
        acc_lesioned = cycle['lesion_results']['accuracy']
        acc_recovered = cycle['recovery_results']['accuracy']
        
        drop = acc_baseline - acc_lesioned
        recovery_delta = acc_recovered - acc_lesioned
        recovery_pct_of_baseline = acc_recovered / acc_baseline if acc_baseline > 0 else 0  # % of baseline restored
        
        text_delta_lesioned = cycle['lesion_contribution']['text_contribution_delta']
        text_delta_recovered = cycle['recovery_contribution']['text_contribution_delta']
        text_rel_recovered = text_delta_recovered / acc_recovered if acc_recovered > 0 else 0
        
        # Vision-only accuracies
        vision_only_baseline = baseline_contribution['vision_only_accuracy']
        vision_only_lesioned = cycle['lesion_contribution']['vision_only_accuracy']
        vision_only_recovered = cycle['recovery_contribution']['vision_only_accuracy']
        
        # RSA metrics
        rsa_baseline = baseline_contribution.get('rsa_vision_fused', None)
        rsa_lesioned = cycle['lesion_contribution'].get('rsa_vision_fused', None)
        rsa_recovered = cycle['recovery_contribution'].get('rsa_vision_fused', None)
        
        full_acc_baseline = baseline_contribution['full_model_accuracy']
        full_acc_recovered = cycle['recovery_contribution']['full_model_accuracy']
        
        rsa_info = ""
        if rsa_baseline is not None and rsa_recovered is not None:
            rsa_info = f"  RSA: {rsa_recovered:.3f}"
        
        logger.info(f"{lesion_pct*100:>6.0f}%      {acc_lesioned:.4f}       {acc_recovered:.4f}       {recovery_pct_of_baseline:>6.1%}       {text_delta_recovered:.4f}{rsa_info}")
        
        text_increased = text_delta_recovered > text_delta_baseline
        relative_text_increased = text_rel_recovered > text_rel_baseline + 0.1
        
        rsa_decreased = False
        if rsa_baseline is not None and rsa_recovered is not None:
            rsa_decreased = rsa_recovered < rsa_baseline - 0.05
        
        compensation_evidence = text_increased or relative_text_increased or rsa_decreased
        
        if recovery_delta > 0.05 and compensation_evidence:
            plasticity_evidence = "STRONG"
        elif recovery_delta > 0.05:
            plasticity_evidence = "WEAK"
        elif recovery_delta > 0:
            plasticity_evidence = "WEAK"
        else:
            plasticity_evidence = "NONE"
        
        result = {
            'experiment': 'unified_crossmodal_plasticity',
            'architecture': 'CrossModalIntegrationModel_Simplified',
            'dataset': dataset,
            'num_classes': num_classes,
            'lesion_percentage': lesion_pct,
            # Accuracy
            'accuracy_baseline': acc_baseline,
            'accuracy_lesioned': acc_lesioned,
            'accuracy_recovered': acc_recovered,
            'accuracy_drop': drop,
            'accuracy_recovery': recovery_delta,
            'recovery_pct_of_baseline': recovery_pct_of_baseline,  # % of baseline restored
            # Vision-only accuracies
            'vision_only_baseline': vision_only_baseline,
            'vision_only_lesioned': vision_only_lesioned,
            'vision_only_recovered': vision_only_recovered,
            # Text contribution
            'text_delta_baseline': text_delta_baseline,
            'text_delta_lesioned': text_delta_lesioned,
            'text_delta_recovered': text_delta_recovered,
            'text_relative_baseline': text_rel_baseline,
            'text_relative_recovered': text_rel_recovered,
            # RSA metrics
            'rsa_vision_fused_baseline': rsa_baseline,
            'rsa_vision_fused_lesioned': rsa_lesioned,
            'rsa_vision_fused_recovered': rsa_recovered,
            # Training info
            'baseline_epochs_trained': baseline_history.get('final_epoch', cfg.training.baseline_epochs),
            'baseline_early_stopped': baseline_history.get('early_stopped', False),
            'baseline_loaded_from_checkpoint': baseline_history.get('loaded_from_checkpoint', False),
            'recovery_epochs_trained': cycle['recovery_history'].get('final_epoch', cfg.training.recovery_epochs),
            'recovery_early_stopped': cycle['recovery_history'].get('early_stopped', False),
            # Interpretation
            'plasticity_evidence': plasticity_evidence,
            'timestamp': datetime.now().isoformat()
        }
        all_final_results.append(result)
    
    logger.info("-" * 70)
    
    # Overall interpretation
    logger.info("\nINTERPRETATION:")
    for result in all_final_results:
        pct = result['lesion_percentage']
        evidence = result['plasticity_evidence']
        recovered_acc = result['accuracy_recovered']
        baseline_pct = result['recovery_pct_of_baseline']
        logger.info(f"  {pct*100:.0f}% lesion: {evidence} plasticity evidence (recovered to {recovered_acc:.4f}, {baseline_pct:.1%} of baseline)")
    
    if interp_results and len(interp_results) >= 2:
        interp_dir = f"{results_dir}/interpretability"
        comparison_results = {}
        
        if 'baseline' in interp_results:
            comparison_results['baseline'] = interp_results['baseline']
        
        for lesion_pct in lesion_percentages:
            pct_int = int(lesion_pct * 100)
            lesioned_key = f'lesioned_{pct_int}'
            recovered_key = f'recovered_{pct_int}'
            
            if lesioned_key in interp_results:
                comparison_results[f'lesioned_{pct_int}%'] = interp_results[lesioned_key]
            if recovered_key in interp_results:
                comparison_results[f'recovered_{pct_int}%'] = interp_results[recovered_key]
        
        if len(comparison_results) >= 2:
            compare_stages(comparison_results, interp_dir, class_names)
            logger.info(f"Cross-stage comparison saved to {interp_dir}")
    
    logger.info("\n" + "=" * 70)
    logger.info("MULTI-LESION COMPARISON")
    logger.info("=" * 70)
    
    multi_lesion_summary = {
        'baseline': {
            'accuracy': acc_baseline,
            'vision_only_accuracy': baseline_contribution['vision_only_accuracy'],
            'text_contribution': text_delta_baseline,
            'text_contribution_relative': text_rel_baseline
        },
        'lesion_results': {}
    }
    
    for result in all_final_results:
        lesion_pct = result['lesion_percentage']
        pct_key = f"{int(lesion_pct*100)}%"
        
        multi_lesion_summary['lesion_results'][pct_key] = {
            'lesion_percentage': lesion_pct,
            'accuracy_lesioned': result['accuracy_lesioned'],
            'accuracy_recovered': result['accuracy_recovered'],
            'accuracy_drop': result['accuracy_drop'],
            'accuracy_recovery': result['accuracy_recovery'],
            'recovery_pct_of_baseline': result['recovery_pct_of_baseline'],
            'vision_only_lesioned': result['vision_only_lesioned'],
            'vision_only_recovered': result['vision_only_recovered'],
            'text_delta_lesioned': result['text_delta_lesioned'],
            'text_delta_recovered': result['text_delta_recovered'],
            'text_relative_recovered': result['text_relative_recovered'],
            'plasticity_evidence': result['plasticity_evidence']
        }
    
    # Save summary
    interp_dir = f"{results_dir}/interpretability"
    os.makedirs(interp_dir, exist_ok=True)
    
    with open(f'{interp_dir}/multi_lesion_comparison.json', 'w') as f:
        json.dump(multi_lesion_summary, f, indent=2)
    
    # Create multi-lesion visualization
    _create_multi_lesion_visualization(all_final_results, acc_baseline, text_delta_baseline, 
                                        text_rel_baseline, interp_dir, logger)
    
    # Save results
    os.makedirs(results_dir, exist_ok=True)
    results_df = pd.DataFrame(all_final_results)
    results_df.to_csv(f"{results_dir}/plasticity_results.csv", index=False)
    
    # Save comparison summary
    summary_path = f"{results_dir}/lesion_comparison.csv"
    comparison_df = results_df[['lesion_percentage', 'accuracy_baseline', 'accuracy_lesioned', 
                                 'accuracy_recovered', 'recovery_pct_of_baseline', 
                                 'vision_only_recovered', 'text_delta_recovered',
                                 'text_relative_recovered', 'plasticity_evidence']]
    comparison_df.to_csv(summary_path, index=False)
    
    logger.info(f"\nResults saved to {results_dir}")
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 70)
    
    return all_final_results


@hydra.main(version_base=None, config_path="../configs", config_name="crossmodal_plasticity")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    run_unified_plasticity_experiment(cfg)


if __name__ == "__main__":
    main()
