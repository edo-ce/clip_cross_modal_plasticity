"""Interpretability techniques for cross-modal plasticity analysis"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from scipy.stats import spearmanr, pearsonr
from scipy.spatial.distance import pdist, squareform
import os
import json
import logging
from typing import Dict, List, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)


class InterpretabilityAnalyzer:
    """Interpretability analysis for cross-modal plasticity experiments"""
    
    def __init__(self, model, class_names: List[str], device: str = 'cuda'):
        self.model = model
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.device = device
        
    def run_full_analysis(self, test_loader, text_prototypes, stage, output_dir, max_samples=2000):
        """Run all interpretability analyses for a given stage"""
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Running interpretability analysis for stage: {stage}")
        
        results = {}
        
        per_class = self.per_class_analysis(test_loader, text_prototypes)
        results['per_class'] = per_class
        self._save_per_class_results(per_class, stage, output_dir)
        
        features = self._extract_features(test_loader, text_prototypes, max_samples)
        self._create_tsne_visualization(features, stage, output_dir)
        
        rsa_results = self.compute_rsa(features)
        results['rsa'] = rsa_results
        self._save_rsa_results(rsa_results, stage, output_dir)
        
        return results
    
    def per_class_analysis(self, test_loader, text_prototypes):
        """Analyze performance and text contribution per class"""
        self.model.eval()
        
        all_labels = []
        all_preds_full = []
        all_preds_vision_only = []
        all_confidences = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Per-class analysis", leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                logits_full, _, _ = self.model(images, text_prototypes)
                probs_full = F.softmax(logits_full, dim=-1)
                preds_full = logits_full.argmax(dim=-1)
                
                logits_vision = self.model.forward_vision_only(images, text_prototypes, use_mean_baseline=False)
                preds_vision = logits_vision.argmax(dim=-1)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds_full.extend(preds_full.cpu().numpy())
                all_preds_vision_only.extend(preds_vision.cpu().numpy())
                all_confidences.extend(probs_full.max(dim=-1).values.cpu().numpy())
        
        all_labels = np.array(all_labels)
        all_preds_full = np.array(all_preds_full)
        all_preds_vision_only = np.array(all_preds_vision_only)
        all_confidences = np.array(all_confidences)
        
        per_class_metrics = {}
        for class_idx in range(self.num_classes):
            mask = all_labels == class_idx
            if mask.sum() == 0:
                continue
                
            class_name = self.class_names[class_idx]
            acc_full = (all_preds_full[mask] == class_idx).mean()
            acc_vision = (all_preds_vision_only[mask] == class_idx).mean()
            text_contrib = acc_full - acc_vision
            avg_conf = all_confidences[mask].mean()
            
            per_class_metrics[class_name] = {
                'class_idx': class_idx,
                'accuracy_full': float(acc_full),
                'accuracy_vision_only': float(acc_vision),
                'text_contribution': float(text_contrib),
                'text_contribution_relative': float(text_contrib / acc_full) if acc_full > 0 else 0,
                'avg_confidence': float(avg_conf),
                'n_samples': int(mask.sum())
            }
        
        cm_full = confusion_matrix(all_labels, all_preds_full, labels=range(self.num_classes))
        cm_vision = confusion_matrix(all_labels, all_preds_vision_only, labels=range(self.num_classes))
        
        overall_acc = (all_preds_full == all_labels).mean()
        overall_vision_acc = (all_preds_vision_only == all_labels).mean()
        
        return {
            'per_class': per_class_metrics,
            'confusion_matrix_full': cm_full.tolist(),
            'confusion_matrix_vision_only': cm_vision.tolist(),
            'overall_accuracy': float(overall_acc),
            'overall_vision_only_accuracy': float(overall_vision_acc),
            'overall_text_contribution': float(overall_acc - overall_vision_acc)
        }
    
    def _extract_features(self, test_loader, text_prototypes, max_samples=2000):
        """Extract vision and fused features from the model"""
        self.model.eval()
        
        vision_features = []
        fused_features = []
        labels_list = []
        
        n_samples = 0
        with torch.no_grad():
            for images, labels in test_loader:
                if n_samples >= max_samples:
                    break
                    
                images = images.to(self.device)
                batch_size = images.size(0)
                
                vision_feat = self.model.encode_vision(images)
                vision_norm = F.normalize(vision_feat, dim=-1)
                
                mean_text = text_prototypes.mean(dim=0, keepdim=True)
                mean_text_batch = mean_text.expand(batch_size, -1)
                combined = vision_norm + mean_text_batch
                fused = self.model.fusion_mlp(combined)
                fused_norm = F.normalize(fused, dim=-1)
                
                vision_features.append(vision_norm.cpu().numpy())
                fused_features.append(fused_norm.cpu().numpy())
                labels_list.extend(labels.numpy())
                
                n_samples += batch_size
        
        return {
            'vision_features': np.vstack(vision_features)[:max_samples],
            'fused_features': np.vstack(fused_features)[:max_samples],
            'labels': np.array(labels_list)[:max_samples]
        }
    
    def _create_tsne_visualization(self, features, stage, output_dir):
        """Create t-SNE visualization of feature spaces"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        labels = features['labels']
        unique_classes = np.unique(labels)
        n_classes = len(unique_classes)
        
        if n_classes <= 10:
            colors = plt.cm.tab10(np.linspace(0, 1, 10))
        else:
            colors = plt.cm.tab20(np.linspace(0, 1, 20))
        
        for idx, (feat_name, feat_data) in enumerate([
            ('Vision Features', features['vision_features']),
            ('Fused Features (Vision + Text)', features['fused_features'])
        ]):
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
            embeddings_2d = tsne.fit_transform(feat_data)
            
            ax = axes[idx]
            
            for class_idx in unique_classes:
                mask = labels == class_idx
                class_name = self.class_names[class_idx] if class_idx < len(self.class_names) else f"Class {class_idx}"
                ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                          c=[colors[class_idx % len(colors)]], label=class_name, alpha=0.6, s=20)
            
            ax.set_title(f'{feat_name}\n({stage.capitalize()})', fontsize=14)
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            
            if n_classes <= 10:
                ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/tsne_{stage}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"  Saved t-SNE visualization: tsne_{stage}.png")
    
    def compute_rsa(self, features):
        """Compute Representational Similarity Analysis"""
        vision_feat = features['vision_features']
        fused_feat = features['fused_features']
        labels = features['labels']
        
        unique_classes = np.unique(labels)
        n_classes = len(unique_classes)
        
        vision_prototypes = np.zeros((n_classes, vision_feat.shape[1]))
        fused_prototypes = np.zeros((n_classes, fused_feat.shape[1]))
        
        for i, class_idx in enumerate(unique_classes):
            mask = labels == class_idx
            vision_prototypes[i] = vision_feat[mask].mean(axis=0)
            fused_prototypes[i] = fused_feat[mask].mean(axis=0)
        
        rdm_vision = squareform(pdist(vision_prototypes, metric='correlation'))
        rdm_fused = squareform(pdist(fused_prototypes, metric='correlation'))
        
        upper_tri_idx = np.triu_indices(n_classes, k=1)
        rdm_vision_flat = rdm_vision[upper_tri_idx]
        rdm_fused_flat = rdm_fused[upper_tri_idx]
        
        rsa_correlation, rsa_pvalue = spearmanr(rdm_vision_flat, rdm_fused_flat)
        
        vision_spread = rdm_vision_flat.mean()
        fused_spread = rdm_fused_flat.mean()
        
        return {
            'rdm_vision': rdm_vision.tolist(),
            'rdm_fused': rdm_fused.tolist(),
            'rsa_correlation': float(rsa_correlation),
            'rsa_pvalue': float(rsa_pvalue),
            'vision_spread': float(vision_spread),
            'fused_spread': float(fused_spread),
            'class_names': [self.class_names[i] for i in unique_classes]
        }
    
    def _save_rsa_results(self, rsa_results, stage, output_dir):
        """Save RSA visualization and results"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        class_names = rsa_results['class_names']
        short_names = [name[:8] + '..' if len(name) > 10 else name for name in class_names]
        
        for idx, (rdm_name, rdm_data) in enumerate([
            ('Vision RDM', np.array(rsa_results['rdm_vision'])),
            ('Fused RDM', np.array(rsa_results['rdm_fused']))
        ]):
            ax = axes[idx]
            sns.heatmap(rdm_data, ax=ax, cmap='viridis', xticklabels=short_names,
                       yticklabels=short_names, square=True, cbar_kws={'label': 'Dissimilarity'})
            ax.set_title(f'{rdm_name}\n({stage.capitalize()})')
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
            plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/rsa_{stage}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"  Saved RSA visualization: rsa_{stage}.png")
        logger.info(f"  RSA correlation (vision vs fused): {rsa_results['rsa_correlation']:.4f}")
    
    def _save_per_class_results(self, per_class, stage, output_dir):
        """Save per-class analysis results and visualization"""
        with open(f'{output_dir}/per_class_{stage}.json', 'w') as f:
            json.dump(per_class, f, indent=2)
        
        metrics = per_class['per_class']
        class_names = list(metrics.keys())
        
        sorted_classes = sorted(class_names, key=lambda x: metrics[x]['text_contribution'], reverse=True)
        
        acc_full = [metrics[c]['accuracy_full'] for c in sorted_classes]
        acc_vision = [metrics[c]['accuracy_vision_only'] for c in sorted_classes]
        text_contrib = [metrics[c]['text_contribution'] for c in sorted_classes]
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        x = np.arange(len(sorted_classes))
        width = 0.35
        
        ax1 = axes[0]
        ax1.bar(x - width/2, acc_full, width, label='Full Model', color='steelblue')
        ax1.bar(x + width/2, acc_vision, width, label='Vision Only', color='coral')
        ax1.set_ylabel('Accuracy')
        ax1.set_title(f'Per-Class Accuracy: Full Model vs Vision-Only ({stage.capitalize()})')
        ax1.set_xticks(x)
        ax1.set_xticklabels(sorted_classes, rotation=45, ha='right')
        ax1.legend()
        ax1.set_ylim(0, 1.1)
        
        ax2 = axes[1]
        colors = ['green' if tc > 0 else 'red' for tc in text_contrib]
        ax2.bar(x, text_contrib, color=colors, alpha=0.7)
        ax2.set_ylabel('Text Contribution (Full - Vision Only)')
        ax2.set_title(f'Per-Class Text Contribution ({stage.capitalize()})')
        ax2.set_xticks(x)
        ax2.set_xticklabels(sorted_classes, rotation=45, ha='right')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/per_class_{stage}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"  Saved per-class analysis: per_class_{stage}.json, per_class_{stage}.png")
        logger.info(f"  Top 3 text-dependent classes: {', '.join(sorted_classes[:3])}")


def compare_stages(stage_results, output_dir, class_names):
    """Compare interpretability results across stages"""
    logger.info("Cross-stage comparison analysis")
    stages = list(stage_results.keys())
    n_stages = len(stages)
    
    def get_stage_color(stage_name):
        if stage_name == 'baseline':
            return 'steelblue'
        elif 'lesioned' in stage_name:
            return 'coral'
        elif 'recovered' in stage_name:
            return 'green'
        return 'gray'
    
    colors = [get_stage_color(s) for s in stages]
    
    fig, ax = plt.subplots(figsize=(max(14, n_stages * 2), 8))
    x = np.arange(len(class_names))
    width = 0.8 / n_stages
    
    for i, stage in enumerate(stages):
        per_class = stage_results[stage]['per_class']['per_class']
        text_contribs = [per_class.get(c, {}).get('text_contribution', 0) for c in class_names]
        offset = (i - n_stages/2 + 0.5) * width
        ax.bar(x + offset, text_contribs, width, label=stage, alpha=0.8, color=colors[i])
    
    ax.set_ylabel('Text Contribution')
    ax.set_title('Per-Class Text Contribution Across All Stages')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comparison_text_contribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    fig, axes = plt.subplots(1, 2, figsize=(max(12, n_stages * 2), 5))
    
    ax1 = axes[0]
    acc_full = [stage_results[s]['per_class']['overall_accuracy'] for s in stages]
    acc_vision = [stage_results[s]['per_class']['overall_vision_only_accuracy'] for s in stages]
    x_stages = np.arange(n_stages)
    width = 0.35
    ax1.bar(x_stages - width/2, acc_full, width, label='Full Model', color='steelblue')
    ax1.bar(x_stages + width/2, acc_vision, width, label='Vision Only', color='coral')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Overall Accuracy Across All Stages')
    ax1.set_xticks(x_stages)
    ax1.set_xticklabels(stages, rotation=45, ha='right')
    ax1.legend()
    ax1.set_ylim(0, 1.0)
    
    ax2 = axes[1]
    text_contrib = [stage_results[s]['per_class']['overall_text_contribution'] for s in stages]
    ax2.bar(x_stages, text_contrib, color=colors)
    ax2.set_ylabel('Text Contribution')
    ax2.set_title('Overall Text Contribution Across All Stages')
    ax2.set_xticks(x_stages)
    ax2.set_xticklabels(stages, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comparison_overall.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved comparison visualizations to {output_dir}")
    
    comparison_data = {
        'stages': stages,
        'overall_metrics': {
            stage: {
                'accuracy': stage_results[stage]['per_class']['overall_accuracy'],
                'vision_only_accuracy': stage_results[stage]['per_class']['overall_vision_only_accuracy'],
                'text_contribution': stage_results[stage]['per_class']['overall_text_contribution'],
                'rsa_correlation': stage_results[stage]['rsa']['rsa_correlation']
            }
            for stage in stages
        }
    }
    
    with open(f'{output_dir}/comparison_summary.json', 'w') as f:
        json.dump(comparison_data, f, indent=2)


def track_recovery_dynamics(history, output_dir):
    """Visualize training metrics during recovery"""
    epochs = list(range(1, len(history['train_loss']) + 1))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss During Recovery')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy During Recovery')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    if 'text_contribution' in history:
        ax3.plot(epochs, history['text_contribution'], 'g-', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Text Contribution')
        ax3.set_title('Text Contribution During Recovery')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Text contribution\nnot tracked per epoch', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Text Contribution During Recovery')
    
    ax4 = axes[1, 1]
    if len(history['val_acc']) > 1:
        improvement = [0] + [history['val_acc'][i] - history['val_acc'][i-1] for i in range(1, len(history['val_acc']))]
        ax4.bar(epochs, improvement, color='steelblue', alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy Change')
        ax4.set_title('Per-Epoch Accuracy Improvement')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/recovery_dynamics.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved recovery dynamics visualization: recovery_dynamics.png")


class TextContributionProver:
    """Analyzes text contribution to model recovery"""
    
    def __init__(self, model, class_names, device='cuda'):
        self.model = model
        self.class_names = class_names
        self.device = device
    
    def compute_feature_alignment(self, test_loader, text_prototypes, num_samples=1000):
        """Measure fused feature alignment with vision vs text directions"""
        self.model.eval()
        
        vision_similarities = []
        text_similarities = []
        vision_projections = []
        text_projections = []
        
        samples_processed = 0
        
        with torch.no_grad():
            text_norm = F.normalize(text_prototypes, dim=-1)
            mean_text = text_norm.mean(dim=0)
            mean_text_norm = F.normalize(mean_text, dim=0)
            
            for images, labels in test_loader:
                if samples_processed >= num_samples:
                    break
                    
                images = images.to(self.device)
                batch_size = images.size(0)
                
                vision_feat = self.model.encode_vision(images)
                vision_norm = F.normalize(vision_feat, dim=-1)
                
                mean_text_batch = mean_text_norm.unsqueeze(0).expand(batch_size, -1)
                combined = vision_norm + mean_text_batch
                fused = combined + self.model.fusion_mlp(combined)
                fused_norm = F.normalize(fused, dim=-1)
                
                vision_sim = (fused_norm * vision_norm).sum(dim=-1)
                vision_similarities.extend(vision_sim.cpu().numpy())
                
                text_sim = fused_norm @ mean_text_norm
                text_similarities.extend(text_sim.cpu().numpy())
                
                vision_proj = (fused_norm * vision_norm).sum(dim=-1).abs()
                vision_projections.extend(vision_proj.cpu().numpy())
                
                text_proj = (fused_norm @ mean_text_norm).abs()
                text_projections.extend(text_proj.cpu().numpy())
                
                samples_processed += batch_size
        
        avg_vision_sim = float(np.mean(vision_similarities))
        avg_text_sim = float(np.mean(text_similarities))
        avg_vision_proj = float(np.mean(vision_projections))
        avg_text_proj = float(np.mean(text_projections))
        
        total_proj = avg_vision_proj + avg_text_proj
        vision_ratio = avg_vision_proj / total_proj if total_proj > 0 else 0.5
        text_ratio = avg_text_proj / total_proj if total_proj > 0 else 0.5
        
        return {
            'vision_similarity': avg_vision_sim,
            'text_similarity': avg_text_sim,
            'vision_projection': avg_vision_proj,
            'text_projection': avg_text_proj,
            'vision_alignment_ratio': float(vision_ratio),
            'text_alignment_ratio': float(text_ratio),
            'num_samples': samples_processed
        }
    
    def compute_text_ablation_curve(self, test_loader, text_prototypes, num_steps=11):
        """Measure accuracy impact by gradually reducing text contribution"""
        self.model.eval()
        
        text_weights = np.linspace(0, 1, num_steps)
        accuracies = []
        
        text_norm = F.normalize(text_prototypes, dim=-1)
        mean_text = F.normalize(text_norm.mean(dim=0, keepdim=True), dim=-1)
        
        for text_weight in text_weights:
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in test_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    batch_size = images.size(0)
                    
                    vision_feat = self.model.encode_vision(images)
                    vision_norm = F.normalize(vision_feat, dim=-1)
                    
                    mean_text_batch = mean_text.expand(batch_size, -1)
                    combined = vision_norm + text_weight * mean_text_batch
                    fused = combined + self.model.fusion_mlp(combined)
                    fused_norm = F.normalize(fused, dim=-1)
                    
                    temperature = torch.exp(self.model.log_temperature)
                    logits = (fused_norm @ text_norm.T) / temperature
                    preds = logits.argmax(dim=-1)
                    
                    correct += (preds == labels).sum().item()
                    total += batch_size
            
            accuracies.append(correct / total)
        
        trapz_fn = getattr(np, 'trapezoid', None) or np.trapz
        auc = trapz_fn(accuracies, text_weights)
        
        marginal_contributions = [0] + [accuracies[i] - accuracies[i-1] for i in range(1, len(accuracies))]
        
        return {
            'text_weights': text_weights.tolist(),
            'accuracies': accuracies,
            'accuracy_at_0_text': accuracies[0],
            'accuracy_at_full_text': accuracies[-1],
            'text_contribution_total': accuracies[-1] - accuracies[0],
            'auc': float(auc),
            'marginal_contributions': marginal_contributions
        }
    
    def analyze_class_recovery_correlation(self, baseline_per_class, recovered_per_class):
        """Analyze correlation between text contribution and recovery"""
        class_names = list(baseline_per_class.keys())
        
        baseline_text_contrib = []
        recovered_text_contrib = []
        recovery_improvement = []
        
        for class_name in class_names:
            if class_name in recovered_per_class:
                b_tc = baseline_per_class[class_name]['text_contribution']
                r_tc = recovered_per_class[class_name]['text_contribution']
                r_acc = recovered_per_class[class_name]['accuracy_full']
                
                baseline_text_contrib.append(b_tc)
                recovered_text_contrib.append(r_tc)
                recovery_improvement.append(r_acc)
        
        corr_text_recovery, p_text_recovery = pearsonr(recovered_text_contrib, recovery_improvement)
        
        text_increase = [r - b for r, b in zip(recovered_text_contrib, baseline_text_contrib)]
        corr_increase_recovery, p_increase_recovery = pearsonr(text_increase, recovery_improvement)
        
        return {
            'correlation_text_vs_recovery': float(corr_text_recovery),
            'p_value_text_vs_recovery': float(p_text_recovery),
            'correlation_text_increase_vs_recovery': float(corr_increase_recovery),
            'p_value_text_increase_vs_recovery': float(p_increase_recovery),
            'mean_text_increase': float(np.mean(text_increase)),
            'classes_with_positive_text_increase': sum(1 for t in text_increase if t > 0),
            'total_classes': len(class_names)
        }


def run_text_contribution_proof(
    model, test_loader, text_prototypes, class_names, baseline_per_class,
    recovered_per_class, output_dir, device='cuda', stage='recovered'
):
    """Run analysis to quantify text contribution to recovery"""
    logger.info("Text contribution proof analysis")
    
    prover = TextContributionProver(model, class_names, device)
    results = {}
    
    alignment_results = prover.compute_feature_alignment(test_loader, text_prototypes)
    results['feature_alignment'] = alignment_results
    logger.info(f"Vision alignment: {alignment_results['vision_alignment_ratio']:.2%}, Text: {alignment_results['text_alignment_ratio']:.2%}")
    
    ablation_results = prover.compute_text_ablation_curve(test_loader, text_prototypes)
    results['text_ablation_curve'] = ablation_results
    logger.info(f"Text contribution: {ablation_results['text_contribution_total']:.4f}")
    
    if baseline_per_class and recovered_per_class:
        corr_results = prover.analyze_class_recovery_correlation(baseline_per_class, recovered_per_class)
        results['class_recovery_correlation'] = corr_results
    
    _create_text_proof_visualizations(results, output_dir, stage)
    
    with open(f'{output_dir}/text_contribution_proof_{stage}.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to {output_dir}/text_contribution_proof_{stage}.json")
    
    return results


def _create_text_proof_visualizations(results, output_dir, stage):
    """Create visualizations for text contribution proof"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    ablation = results['text_ablation_curve']
    ax1.plot(ablation['text_weights'], ablation['accuracies'], 'b-o', linewidth=2, markersize=6)
    ax1.fill_between(ablation['text_weights'], 0, ablation['accuracies'], alpha=0.3, color='blue')
    ax1.axhline(y=ablation['accuracy_at_0_text'], color='red', linestyle='--',
               label=f'Vision-only: {ablation["accuracy_at_0_text"]:.2%}')
    ax1.axhline(y=ablation['accuracy_at_full_text'], color='green', linestyle='--',
               label=f'Full model: {ablation["accuracy_at_full_text"]:.2%}')
    ax1.set_xlabel('Text Weight (0 = vision only, 1 = full model)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'Text Ablation Curve ({stage.capitalize()})\nText Contribution = {ablation["text_contribution_total"]:.2%}')
    ax1.legend()
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, max(ablation['accuracies']) * 1.1)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    alignment = results['feature_alignment']
    
    categories = ['Similarity', 'Alignment\nRatio']
    vision_vals = [alignment['vision_similarity'], alignment['vision_alignment_ratio']]
    text_vals = [alignment['text_similarity'], alignment['text_alignment_ratio']]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, vision_vals, width, label='Vision', color='coral', edgecolor='black')
    bars2 = ax2.bar(x + width/2, text_vals, width, label='Text', color='steelblue', edgecolor='black')
    
    ax2.set_ylabel('Value')
    ax2.set_title(f'Feature Alignment ({stage.capitalize()})')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()
    ax2.set_ylim(0, 1.1)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, height + 0.02, f'{height:.2f}', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/text_contribution_proof_{stage}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"  Saved visualization: text_contribution_proof_{stage}.png")
