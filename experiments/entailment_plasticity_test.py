#!/usr/bin/env python3
"""Cross-Modal Plasticity Experiment for visual entailment tasks."""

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

from src.models.entailment_model import CrossModalEntailmentModel
from src.data.entailment_datasets import get_entailment_dataloaders, get_label_names, get_dataset_info
from src.training.entailment_training import (
    train_entailment_model, run_text_contribution_analysis
)
from src.utils.logging import setup_logger
from src.utils.metrics import set_seed
from src.analysis.entailment_interpretability import (
    EntailmentInterpretabilityAnalyzer, compare_stages, track_recovery_dynamics
)
from src.analysis.head_importance import (
    compute_head_importance_entailment as compute_head_importance, get_heads_to_lesion
)


def evaluate_with_metrics(model, dataloader, device="cuda", logger=None):
    """Evaluate model accuracy."""
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            images = batch['images'].to(device)
            hypotheses = batch['hypotheses']
            labels = batch['labels'].to(device)
            
            logits, _ = model(images, hypotheses)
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
    importance_scores, lesion_percentage, cfg, device, checkpoint_dir,
    results_dir, logger, run_interpretability=False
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
    lesion_results = evaluate_with_metrics(model, test_loader, device, logger)
    
    # Text contribution after lesion
    logger.info("\nLesioned Text Contribution:")
    lesion_contribution = run_text_contribution_analysis(
        model, test_loader, device, num_samples=2000, logger=logger
    )
    
    # Interpretability analysis
    lesion_interp_results = None
    if run_interpretability:
        logger.info("\n" + "-" * 70)
        logger.info(f"Running interpretability analysis for LESIONED ({lesion_percentage*100:.0f}%)...")
        logger.info("-" * 70)
        
        interp_dir = f"{results_dir}/interpretability"
        analyzer = EntailmentInterpretabilityAnalyzer(model, device)
        lesion_interp_results = analyzer.run_full_analysis(
            val_loader, f'lesioned_{int(lesion_percentage*100)}', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
    
    logger.info(f"\n{'='*70}")
    logger.info(f"LESION {lesion_percentage*100:.0f}%: Recovery Training")
    logger.info("=" * 70)
    
    recovery_checkpoint = f"{checkpoint_dir}/recovered_model_lesion{int(lesion_percentage*100)}.pt"
    
    model, recovery_history = train_entailment_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.training.recovery_epochs,
        learning_rate=cfg.training.learning_rate * cfg.training.get('recovery_lr_factor', 0.1),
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
    recovery_results = evaluate_with_metrics(model, test_loader, device, logger)
    
    # Text contribution after recovery
    logger.info("\nRecovery Text Contribution:")
    recovery_contribution = run_text_contribution_analysis(
        model, test_loader, device, num_samples=2000, logger=logger
    )
    
    # Interpretability analysis
    recovery_interp_results = None
    if run_interpretability:
        logger.info("\n" + "-" * 70)
        logger.info(f"Running interpretability analysis for RECOVERED ({lesion_percentage*100:.0f}%)...")
        logger.info("-" * 70)
        
        interp_dir = f"{results_dir}/interpretability"
        analyzer = EntailmentInterpretabilityAnalyzer(model, device)
        recovery_interp_results = analyzer.run_full_analysis(
            val_loader, f'recovered_{int(lesion_percentage*100)}', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
        
        if cfg.interpretability.get('run_recovery_dynamics', True):
            track_recovery_dynamics(recovery_history, interp_dir, f'recovery_{int(lesion_percentage*100)}')
    
    return {
        'lesion_percentage': lesion_percentage,
        'lesion_results': lesion_results,
        'lesion_contribution': lesion_contribution,
        'lesion_interp_results': lesion_interp_results,
        'recovery_results': recovery_results,
        'recovery_contribution': recovery_contribution,
        'recovery_history': recovery_history,
        'recovery_interp_results': recovery_interp_results
    }


def _create_multi_lesion_visualization(
    all_results: list,
    baseline_accuracy: float,
    baseline_text_delta: float,
    output_dir: str,
    logger
):
    """Create comprehensive visualization comparing all lesion percentages."""
    import matplotlib.pyplot as plt
    
    lesion_pcts = [r['lesion_percentage'] * 100 for r in all_results]
    
    acc_lesioned = [r['accuracy_lesioned'] for r in all_results]
    acc_recovered = [r['accuracy_recovered'] for r in all_results]
    recovery_pct_of_baseline = [r.get('recovery_pct_of_baseline', r['accuracy_recovered']/baseline_accuracy if baseline_accuracy > 0 else 0) for r in all_results]
    text_delta_recovered = [r['text_delta_recovered'] for r in all_results]
    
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
    
    # 2. Recovery as % of baseline
    ax2 = axes[0, 1]
    ax2.bar(lesion_pcts, [r * 100 for r in recovery_pct_of_baseline], color='#3498db', width=8)
    ax2.axhline(y=100, color='green', linestyle='--', label='Baseline (100%)')
    ax2.set_xlabel('Lesion Percentage (%)')
    ax2.set_ylabel('% of Baseline Accuracy Restored')
    ax2.set_title('Recovery as Percentage of Baseline')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Text contribution delta
    ax3 = axes[1, 0]
    ax3.axhline(y=baseline_text_delta, color='green', linestyle='--', linewidth=2, label=f'Baseline ({baseline_text_delta:.4f})')
    ax3.plot(lesion_pcts, text_delta_recovered, 'bs-', linewidth=2, markersize=8, label='Recovered')
    ax3.set_xlabel('Lesion Percentage (%)')
    ax3.set_ylabel('Text Contribution (Full - Vision)')
    ax3.set_title('Text Contribution After Recovery')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Summary table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    table_data = []
    for r in all_results:
        pct_of_base = r.get('recovery_pct_of_baseline', r['accuracy_recovered']/baseline_accuracy if baseline_accuracy > 0 else 0)
        table_data.append([
            f"{r['lesion_percentage']*100:.0f}%",
            f"{r['accuracy_lesioned']:.3f}",
            f"{r['accuracy_recovered']:.3f}",
            f"{pct_of_base:.1%}",
            f"{r['text_delta_recovered']:.4f}"
        ])
    
    table = ax4.table(
        cellText=table_data,
        colLabels=['Lesion %', 'Lesioned Acc', 'Recovered Acc', '% of Baseline', 'Text Contrib'],
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax4.set_title('Summary by Lesion Level', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multi_lesion_comparison.png'), dpi=150)
    plt.close()
    
    if logger:
        logger.info(f"Saved multi-lesion visualization to {output_dir}")


@hydra.main(version_base=None, config_path="../configs", config_name="entailment_plasticity")
def main(cfg: DictConfig):
    """Main entry point for the entailment plasticity experiment."""
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg.training.seed)
    
    output_dir = cfg.paths.output_dir
    checkpoint_dir = cfg.paths.checkpoint_dir
    results_dir = cfg.paths.results_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    baseline_checkpoint_path = cfg.get("checkpoint", {}).get("baseline_path", None)
    head_importance_checkpoint_path = cfg.get("checkpoint", {}).get("head_importance_path", None)
    
    logger = setup_logger(
        name="entailment_plasticity",
        log_dir=output_dir
    )
    
    logger.info("=" * 70)
    logger.info("VISUAL ENTAILMENT CROSS-MODAL PLASTICITY EXPERIMENT")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    logger.info(f"Dataset: SNLI-VE (Visual Entailment)")
    logger.info(f"Output directory: {output_dir}")
    
    if baseline_checkpoint_path:
        logger.info(f"Baseline checkpoint: {baseline_checkpoint_path}")
    else:
        logger.info("Baseline checkpoint: None (will train from scratch)")
    
    if head_importance_checkpoint_path:
        logger.info(f"Head importance: {head_importance_checkpoint_path}")
    else:
        logger.info("Head importance: None (will compute from scratch)")
    
    logger.info("\nConfiguration:")
    logger.info(OmegaConf.to_yaml(cfg))
    
    logger.info("\n" + "=" * 70)
    logger.info("LOADING DATA")
    logger.info("=" * 70)
    
    train_loader, val_loader, test_loader = get_entailment_dataloaders(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        clip_model_name=cfg.model.name,
        max_train_samples=cfg.data.get('max_train_samples', None),
        max_val_samples=cfg.data.get('max_val_samples', None),
        max_test_samples=cfg.data.get('max_test_samples', None),
        cache_dir=cfg.data.get('cache_dir', None),
        image_dir=cfg.data.get('image_dir', None),
        data_dir=cfg.data.get('data_dir', cfg.data.get('root', './data')),
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    label_names = get_label_names()
    dataset_info = get_dataset_info()
    logger.info(f"Labels: {label_names}")
    
    logger.info("\n" + "=" * 70)
    logger.info("CREATING MODEL")
    logger.info("=" * 70)
    
    model = CrossModalEntailmentModel(
        clip_model_name=cfg.model.name,
        num_labels=3,
        fusion_hidden_dim=cfg.model.fusion_hidden_dim,
        dropout=cfg.model.dropout,
        device=device
    )
    
    param_counts = model.count_parameters()
    logger.info("Model created:")
    logger.info(f"  Fusion MLP: {param_counts['fusion_mlp']:,} params")
    logger.info(f"  Classifier: {param_counts['classifier']:,} params")
    logger.info(f"  Total trainable: {param_counts['total_trainable']:,} params")
    logger.info(f"  CLIP frozen: {param_counts['clip_frozen']:,} params")
    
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
        
        early_stopping_patience = cfg.training.get("early_stopping_patience", 5)
        early_stopping_min_delta = cfg.training.get("early_stopping_min_delta", 0.001)
        
        baseline_checkpoint = f"{checkpoint_dir}/baseline_model.pt"
        
        model, baseline_history = train_entailment_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=cfg.training.baseline_epochs,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            optimizer_name=cfg.training.optimizer,
            scheduler_name=cfg.training.scheduler,
            warmup_epochs=cfg.training.warmup_epochs,
            max_grad_norm=cfg.training.max_grad_norm,
            device=device,
            logger=logger,
            checkpoint_path=baseline_checkpoint,
            stage_name="baseline",
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta
        )
        
        if baseline_history.get("early_stopped", False):
            logger.info(f"Baseline training early stopped at epoch {baseline_history['final_epoch']}/{baseline_history['total_epochs']}")
    
    baseline_state_dict = model.get_trainable_state_dict()
    
    logger.info("\nComputing global mean hypothesis for evaluation...")
    model.compute_mean_hypothesis(train_loader, num_samples=5000, device=device)
    logger.info("Global mean hypothesis computed and cached")
    
    # Evaluate baseline
    logger.info("\nBaseline Evaluation:")
    baseline_results = evaluate_with_metrics(model, test_loader, device, logger)
    baseline_accuracy = baseline_results['accuracy']
    
    # Baseline text contribution
    logger.info("\nBaseline Text Contribution:")
    baseline_contribution = run_text_contribution_analysis(
        model, test_loader, device, num_samples=2000, logger=logger
    )
    baseline_text_delta = baseline_contribution['text_contribution_delta']
    
    if cfg.interpretability.get('enabled', True):
        logger.info("Running interpretability analysis for BASELINE...")
        interp_dir = f"{results_dir}/interpretability"
        os.makedirs(interp_dir, exist_ok=True)
        analyzer = EntailmentInterpretabilityAnalyzer(model, device)
        baseline_interp = analyzer.run_full_analysis(
            val_loader, 'baseline', interp_dir,
            max_samples=cfg.interpretability.get('max_samples', 2000)
        )
    
    logger.info("\n" + "=" * 70)
    logger.info("HEAD IMPORTANCE ANALYSIS")
    logger.info("=" * 70)
    
    importance_path = f"{results_dir}/head_importance.json"
    
    if head_importance_checkpoint_path and os.path.exists(head_importance_checkpoint_path):
        logger.info(f"Loading head importance from: {head_importance_checkpoint_path}")
        with open(head_importance_checkpoint_path, 'r') as f:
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
        if head_importance_checkpoint_path:
            logger.info(f"Head importance file not found at {head_importance_checkpoint_path}, computing from scratch")
        else:
            logger.info("Computing head importance from scratch")
        
        importance_scores = compute_head_importance(
            model, train_loader, device,
            num_samples=cfg.analyze.num_samples,
            logger=logger
        )
        
        with open(importance_path, 'w') as f:
            json.dump({str(k): v for k, v in importance_scores.items()}, f, indent=2)
        logger.info(f"Saved head importance to {importance_path}")
    
    lesion_percentages = cfg.lesion.percentages
    all_results = []
    run_interpretability = cfg.interpretability.get('run_for_all_lesions', True)
    
    for lesion_pct in lesion_percentages:
        cycle_results = run_lesion_recovery_cycle(
            model=model,
            baseline_state_dict=baseline_state_dict,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            importance_scores=importance_scores,
            lesion_percentage=lesion_pct,
            cfg=cfg,
            device=device,
            checkpoint_dir=checkpoint_dir,
            results_dir=results_dir,
            logger=logger,
            run_interpretability=run_interpretability
        )
        
        lesion_accuracy = cycle_results['lesion_results']['accuracy']
        recovery_accuracy = cycle_results['recovery_results']['accuracy']
        
        performance_drop = baseline_accuracy - lesion_accuracy
        recovery_amount = recovery_accuracy - lesion_accuracy
        recovery_pct_of_baseline = recovery_accuracy / baseline_accuracy if baseline_accuracy > 0 else 0
        
        rsa_baseline = baseline_contribution.get('rsa_vision_fused', None)
        rsa_lesioned = cycle_results['lesion_contribution'].get('rsa_vision_fused', None)
        rsa_recovered = cycle_results['recovery_contribution'].get('rsa_vision_fused', None)
        
        result_summary = {
            'lesion_percentage': lesion_pct,
            'accuracy_baseline': baseline_accuracy,
            'accuracy_lesioned': lesion_accuracy,
            'accuracy_recovered': recovery_accuracy,
            'performance_drop': performance_drop,
            'recovery_amount': recovery_amount,
            'recovery_pct_of_baseline': recovery_pct_of_baseline,  # % of baseline restored
            'text_delta_baseline': baseline_text_delta,
            'text_delta_lesioned': cycle_results['lesion_contribution']['text_contribution_delta'],
            'text_delta_recovered': cycle_results['recovery_contribution']['text_contribution_delta'],
            'vision_only_baseline': baseline_contribution['vision_only_accuracy'],
            'vision_only_lesioned': cycle_results['lesion_contribution']['vision_only_accuracy'],
            'vision_only_recovered': cycle_results['recovery_contribution']['vision_only_accuracy'],
            # RSA metrics - key for compensation evidence
            'rsa_vision_fused_baseline': rsa_baseline,
            'rsa_vision_fused_lesioned': rsa_lesioned,
            'rsa_vision_fused_recovered': rsa_recovered,
        }
        all_results.append(result_summary)
        
        logger.info(f"\n" + "=" * 70)
        logger.info(f"SUMMARY: Lesion {lesion_pct*100:.0f}%")
        logger.info("=" * 70)
        logger.info(f"  Baseline accuracy:    {baseline_accuracy:.4f}")
        logger.info(f"  Lesioned accuracy:    {lesion_accuracy:.4f} (drop: {performance_drop:.4f})")
        logger.info(f"  Recovered accuracy:   {recovery_accuracy:.4f} ({recovery_pct_of_baseline:.1%} of baseline)")
        logger.info(f"  Text contribution (mean baseline):")
        logger.info(f"    Baseline: {baseline_text_delta:.4f}")
        logger.info(f"    Lesioned: {result_summary['text_delta_lesioned']:.4f}")
        logger.info(f"    Recovered: {result_summary['text_delta_recovered']:.4f}")
        if rsa_baseline is not None:
            logger.info(f"  RSA (vision vs fused) [lower = more compensation]:")
            logger.info(f"    Baseline: {rsa_baseline:.4f}")
            logger.info(f"    Lesioned: {rsa_lesioned:.4f}" if rsa_lesioned else "    Lesioned: N/A")
            logger.info(f"    Recovered: {rsa_recovered:.4f}" if rsa_recovered else "    Recovered: N/A")
    
    logger.info("\n" + "=" * 70)
    logger.info("SAVING RESULTS")
    logger.info("=" * 70)
    
    results_df = pd.DataFrame(all_results)
    for r in all_results:
        pct = int(r['lesion_percentage'] * 100)
        csv_path = f"{results_dir}/{pct}_plasticity_results.csv"
        pd.DataFrame([r]).to_csv(csv_path, index=False)
        logger.info(f"Saved results to {csv_path}")
    
    _create_multi_lesion_visualization(
        all_results, baseline_accuracy, baseline_text_delta,
        results_dir, logger
    )
    
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 70)
    
    logger.info("\nResults Summary:")
    for r in all_results:
        logger.info(
            f"  Lesion {r['lesion_percentage']*100:3.0f}%: "
            f"Lesioned {r['accuracy_lesioned']:.4f} -> "
            f"Recovered {r['accuracy_recovered']:.4f} "
            f"({r['recovery_pct_of_baseline']:.1%} of baseline)"
        )
    
    logger.info(f"\nResults saved to: {results_dir}")
    
    return all_results


if __name__ == "__main__":
    main()
