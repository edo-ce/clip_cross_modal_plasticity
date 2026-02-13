"""Interpretability analysis for visual entailment experiments"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import os
import json
import logging
from typing import Dict
from tqdm import tqdm

logger = logging.getLogger(__name__)

LABEL_NAMES = ['entailment', 'neutral', 'contradiction']


class EntailmentInterpretabilityAnalyzer:
    """Interpretability analysis for visual entailment experiments"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.label_names = LABEL_NAMES
        self.num_labels = len(LABEL_NAMES)
        
    def run_full_analysis(self, dataloader, stage, output_dir, max_samples=2000):
        """Run all interpretability analyses for a given stage"""
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Running interpretability analysis for stage: {stage}")
        
        results = {}
        
        per_label = self.per_label_analysis(dataloader)
        results['per_label'] = per_label
        self._save_per_label_results(per_label, stage, output_dir)
        
        features = self._extract_features(dataloader, max_samples)
        self._create_tsne_visualization(features, stage, output_dir)
        
        text_contrib = self._detailed_text_contribution(dataloader, max_samples)
        results['text_contribution'] = text_contrib
        self._save_text_contribution_results(text_contrib, stage, output_dir)
        
        return results
    
    def per_label_analysis(self, dataloader):
        """Analyze performance and text contribution per entailment label"""
        self.model.eval()
        
        all_labels = []
        all_preds_full = []
        all_preds_vision_only = []
        all_confidences = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Per-label analysis", leave=False):
                images = batch['images'].to(self.device)
                hypotheses = batch['hypotheses']
                labels = batch['labels'].to(self.device)
                
                logits_full, _ = self.model(images, hypotheses)
                probs_full = F.softmax(logits_full, dim=-1)
                preds_full = logits_full.argmax(dim=-1)
                
                logits_vision, _ = self.model.forward_vision_only(images, hypotheses)
                preds_vision = logits_vision.argmax(dim=-1)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds_full.extend(preds_full.cpu().numpy())
                all_preds_vision_only.extend(preds_vision.cpu().numpy())
                all_confidences.extend(probs_full.max(dim=-1).values.cpu().numpy())
        
        all_labels = np.array(all_labels)
        all_preds_full = np.array(all_preds_full)
        all_preds_vision_only = np.array(all_preds_vision_only)
        all_confidences = np.array(all_confidences)
        
        per_label_metrics = {}
        for label_idx, label_name in enumerate(self.label_names):
            mask = all_labels == label_idx
            if mask.sum() == 0:
                continue
            
            acc_full = (all_preds_full[mask] == label_idx).mean()
            acc_vision = (all_preds_vision_only[mask] == label_idx).mean()
            text_contrib = acc_full - acc_vision
            avg_conf = all_confidences[mask].mean()
            
            per_label_metrics[label_name] = {
                'label_idx': label_idx,
                'accuracy_full': float(acc_full),
                'accuracy_vision_only': float(acc_vision),
                'text_contribution': float(text_contrib),
                'text_contribution_relative': float(text_contrib / acc_full) if acc_full > 0 else 0,
                'avg_confidence': float(avg_conf),
                'n_samples': int(mask.sum())
            }
        
        cm_full = confusion_matrix(all_labels, all_preds_full, labels=range(self.num_labels))
        cm_vision = confusion_matrix(all_labels, all_preds_vision_only, labels=range(self.num_labels))
        
        overall_acc = (all_preds_full == all_labels).mean()
        overall_vision_acc = (all_preds_vision_only == all_labels).mean()
        
        return {
            'per_label': per_label_metrics,
            'confusion_matrix_full': cm_full.tolist(),
            'confusion_matrix_vision_only': cm_vision.tolist(),
            'overall_accuracy': float(overall_acc),
            'overall_vision_only_accuracy': float(overall_vision_acc),
            'overall_text_contribution': float(overall_acc - overall_vision_acc)
        }
    
    def _extract_features(self, dataloader, max_samples=2000):
        """Extract vision and fused features from the model"""
        self.model.eval()
        
        vision_features_list = []
        fused_features_list = []
        labels_list = []
        predictions_list = []
        correct_list = []
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting features", leave=False):
                if total >= max_samples:
                    break
                
                images = batch['images'].to(self.device)
                hypotheses = batch['hypotheses']
                labels = batch['labels']
                
                vision_feat = self.model.encode_vision(images)
                vision_feat = F.normalize(vision_feat, dim=-1)
                
                logits, fused_feat = self.model(images, hypotheses)
                preds = logits.argmax(dim=-1)
                
                vision_features_list.append(vision_feat.cpu().numpy())
                fused_features_list.append(fused_feat.cpu().numpy())
                labels_list.append(labels.numpy())
                predictions_list.append(preds.cpu().numpy())
                correct_list.append((preds.cpu() == labels).numpy())
                
                total += images.size(0)
        
        return {
            'vision': np.concatenate(vision_features_list),
            'fused': np.concatenate(fused_features_list),
            'labels': np.concatenate(labels_list),
            'predictions': np.concatenate(predictions_list),
            'correct': np.concatenate(correct_list)
        }
    
    def _create_tsne_visualization(self, features, stage, output_dir):
        """Create t-SNE visualizations of features"""
        fused = features['fused']
        labels = features['labels']
        correct = features['correct']
        
        max_vis = 2000
        if len(fused) > max_vis:
            indices = np.random.choice(len(fused), max_vis, replace=False)
            fused = fused[indices]
            labels = labels[indices]
            correct = correct[indices]
        
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        embeddings = tsne.fit_transform(fused)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        
        ax = axes[0]
        for i, label_name in enumerate(self.label_names):
            mask = labels == i
            ax.scatter(embeddings[mask, 0], embeddings[mask, 1], c=colors[i],
                      label=label_name, alpha=0.6, s=20)
        ax.set_title(f't-SNE by Entailment Label ({stage})')
        ax.legend()
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        
        ax = axes[1]
        colors_correct = ['#e74c3c', '#2ecc71']
        for i, name in enumerate(['Incorrect', 'Correct']):
            mask = correct == i
            ax.scatter(embeddings[mask, 0], embeddings[mask, 1], c=colors_correct[i],
                      label=name, alpha=0.6, s=20)
        ax.set_title(f't-SNE by Correctness ({stage})')
        ax.legend()
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'tsne_{stage}.png'), dpi=150)
        plt.close()
    
    def _detailed_text_contribution(self, dataloader, max_samples=2000):
        """Detailed text contribution analysis with per-label breakdown"""
        self.model.eval()
        
        results = {label: {'full_correct': 0, 'vision_correct': 0, 'hyp_correct': 0, 'total': 0}
                   for label in self.label_names}
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Text contribution analysis", leave=False):
                if total >= max_samples:
                    break
                
                images = batch['images'].to(self.device)
                hypotheses = batch['hypotheses']
                labels = batch['labels'].to(self.device)
                
                logits_full, _ = self.model(images, hypotheses)
                preds_full = logits_full.argmax(dim=-1)
                
                logits_vision, _ = self.model.forward_vision_only(images, hypotheses)
                preds_vision = logits_vision.argmax(dim=-1)
                
                logits_hyp, _ = self.model.forward_hypothesis_only(images, hypotheses)
                preds_hyp = logits_hyp.argmax(dim=-1)
                
                for i, label_name in enumerate(self.label_names):
                    mask = labels == i
                    results[label_name]['full_correct'] += (preds_full[mask] == labels[mask]).sum().item()
                    results[label_name]['vision_correct'] += (preds_vision[mask] == labels[mask]).sum().item()
                    results[label_name]['hyp_correct'] += (preds_hyp[mask] == labels[mask]).sum().item()
                    results[label_name]['total'] += mask.sum().item()
                
                total += images.size(0)
        
        analysis = {}
        for label_name in self.label_names:
            r = results[label_name]
            if r['total'] > 0:
                full_acc = r['full_correct'] / r['total']
                vision_acc = r['vision_correct'] / r['total']
                hyp_acc = r['hyp_correct'] / r['total']
                analysis[label_name] = {
                    'full_accuracy': full_acc,
                    'vision_only_accuracy': vision_acc,
                    'hypothesis_only_accuracy': hyp_acc,
                    'text_contribution': full_acc - vision_acc,
                    'n_samples': r['total']
                }
        
        return analysis
    
    def _save_per_label_results(self, results, stage, output_dir):
        """Save per-label analysis results"""
        json_path = os.path.join(output_dir, f'per_label_analysis_{stage}.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        if 'per_label' in results and results['per_label']:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            labels = list(results['per_label'].keys())
            full_accs = [results['per_label'][l]['accuracy_full'] for l in labels]
            vision_accs = [results['per_label'][l]['accuracy_vision_only'] for l in labels]
            text_contribs = [results['per_label'][l]['text_contribution'] for l in labels]
            
            x = np.arange(len(labels))
            width = 0.35
            
            ax = axes[0]
            ax.bar(x - width/2, full_accs, width, label='Full Model', color='#3498db')
            ax.bar(x + width/2, vision_accs, width, label='Vision Only', color='#e74c3c')
            ax.set_ylabel('Accuracy')
            ax.set_title(f'Accuracy by Entailment Label ({stage})')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.legend()
            ax.set_ylim(0, 1)
            
            ax = axes[1]
            colors = ['#2ecc71' if tc > 0 else '#e74c3c' for tc in text_contribs]
            ax.bar(labels, text_contribs, color=colors)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.set_ylabel('Text Contribution (Full - Vision)')
            ax.set_title(f'Text Contribution by Label ({stage})')
            ax.set_xticklabels(labels, rotation=45, ha='right')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'per_label_analysis_{stage}.png'), dpi=150)
            plt.close()
        
        if 'confusion_matrix_full' in results:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            cm_full = np.array(results['confusion_matrix_full'])
            cm_vision = np.array(results['confusion_matrix_vision_only'])
            
            for ax, cm, title in [(axes[0], cm_full, 'Full Model'), 
                                  (axes[1], cm_vision, 'Vision Only')]:
                cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
                sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                           xticklabels=self.label_names, yticklabels=self.label_names, ax=ax)
                ax.set_title(f'Confusion Matrix - {title} ({stage})')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('True')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'confusion_matrix_{stage}.png'), dpi=150)
            plt.close()
    
    def _save_text_contribution_results(self, results, stage, output_dir):
        """Save text contribution analysis results"""
        json_path = os.path.join(output_dir, f'text_contribution_{stage}.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)


def compare_stages(results, output_dir, logger=None):
    """Compare interpretability results across stages"""
    os.makedirs(output_dir, exist_ok=True)
    
    stages = list(results.keys())
    if len(stages) < 2:
        if logger:
            logger.warning("Need at least 2 stages to compare")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    stage_labels = []
    full_accs = []
    vision_accs = []
    
    for stage in stages:
        if 'per_label' in results[stage]:
            stage_labels.append(stage)
            full_accs.append(results[stage]['per_label']['overall_accuracy'])
            vision_accs.append(results[stage]['per_label']['overall_vision_only_accuracy'])
    
    x = np.arange(len(stage_labels))
    width = 0.35
    
    ax.bar(x - width/2, full_accs, width, label='Full Model', color='#3498db')
    ax.bar(x + width/2, vision_accs, width, label='Vision Only', color='#e74c3c')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy Across Stages')
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels)
    ax.legend()
    ax.set_ylim(0, 1)
    
    ax = axes[1]
    text_contribs = [full - vision for full, vision in zip(full_accs, vision_accs)]
    colors = ['#2ecc71' if tc > 0 else '#e74c3c' for tc in text_contribs]
    ax.bar(stage_labels, text_contribs, color=colors)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Text Contribution')
    ax.set_title('Text Contribution Across Stages')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'stage_comparison.png'), dpi=150)
    plt.close()


def track_recovery_dynamics(history, output_dir, stage_name="recovery"):
    """Visualize training dynamics during recovery"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{stage_name.capitalize()} Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    ax.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    ax.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{stage_name.capitalize()} Training Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{stage_name}_dynamics.png'), dpi=150)
    plt.close()
