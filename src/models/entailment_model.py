"""Cross-Modal Visual Entailment Model for cross-modal plasticity experiments"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from typing import Dict, List, Tuple, Optional, Set

from .lesioning import AttentionLesionHook


class CrossModalEntailmentModel(nn.Module):
    """Model for cross-modal plasticity experiments on Visual Entailment"""
    
    def __init__(
        self,
        clip_model_name: str = "ViT-B/32",
        num_labels: int = 3,
        fusion_hidden_dim: int = 512,
        dropout: float = 0.1,
        temperature: float = 0.07,
        device: str = "cuda",
        **kwargs
    ):
        super().__init__()
        
        self.clip_model_name = clip_model_name
        self.num_labels = num_labels
        self.device = device
        self.fusion_hidden_dim = fusion_hidden_dim
        
        self.clip_model, self.preprocess = clip.load(clip_model_name, device=device)
        self.embed_dim = self.clip_model.visual.output_dim
        
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        self.num_layers = len(self.clip_model.visual.transformer.resblocks)
        self.num_vision_heads = self.clip_model.visual.transformer.resblocks[0].attn.num_heads
        self.hidden_dim = self.clip_model.visual.transformer.width
        self.head_dim = self.hidden_dim // self.num_vision_heads
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim)
        )
        
        self.classifier = nn.Linear(self.embed_dim, num_labels)
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))
        
        self.lesioned_heads: Dict[int, Set[int]] = {i: set() for i in range(self.num_layers)}
        self.lesion_hooks: Dict[int, AttentionLesionHook] = {}
        self.hook_handles: List = []
        self._register_lesion_hooks()
        
        self._mean_hypothesis: Optional[torch.Tensor] = None
        
        self.fusion_mlp = self.fusion_mlp.to(device)
        self.classifier = self.classifier.to(device)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def _register_lesion_hooks(self):
        for layer_idx, block in enumerate(self.clip_model.visual.transformer.resblocks):
            hook = AttentionLesionHook(
                layer_idx=layer_idx,
                num_heads=self.num_vision_heads,
                head_dim=self.head_dim,
                lesioned_heads=self.lesioned_heads[layer_idx]
            )
            handle = block.attn.register_forward_hook(hook)
            self.lesion_hooks[layer_idx] = hook
            self.hook_handles.append(handle)
    
    @property
    def temperature(self) -> float:
        return torch.exp(self.log_temperature).item()
    
    def lesion_heads(self, heads_to_lesion: List[Tuple[str, int]]):
        """Mark specific vision encoder heads for lesioning"""
        self.clear_lesions()
        for layer_name, head_idx in heads_to_lesion:
            if layer_name.startswith("layer_"):
                layer_idx = int(layer_name.split("_")[1])
                if 0 <= layer_idx < self.num_layers:
                    self.lesioned_heads[layer_idx].add(head_idx)
        self._sync_lesion_hooks()
    
    def clear_lesions(self):
        """Remove all lesions from vision encoder"""
        for layer_idx in range(self.num_layers):
            self.lesioned_heads[layer_idx].clear()
        self._sync_lesion_hooks()
    
    def _sync_lesion_hooks(self):
        for layer_idx in range(self.num_layers):
            self.lesion_hooks[layer_idx].lesioned_heads = set(self.lesioned_heads[layer_idx])
    
    def set_lesion_enabled(self, enabled: bool):
        for hook in self.lesion_hooks.values():
            hook.enabled = enabled
    
    def get_lesion_status(self) -> Dict:
        total_heads = self.num_layers * self.num_vision_heads
        lesioned_count = sum(len(heads) for heads in self.lesioned_heads.values())
        return {
            "total_heads": total_heads,
            "lesioned_count": lesioned_count,
            "lesion_percentage": lesioned_count / total_heads if total_heads > 0 else 0,
            "lesioned_heads_by_layer": {
                f"layer_{idx}": list(heads) 
                for idx, heads in self.lesioned_heads.items() if heads
            }
        }
    
    def encode_vision(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images using CLIP vision encoder"""
        with torch.no_grad():
            features = self.clip_model.encode_image(images)
        return features.float()
    
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode text strings using CLIP text encoder"""
        text_tokens = clip.tokenize(texts, truncate=True).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
        return text_features.float()
    
    def encode_hypotheses(self, hypotheses: List[str]) -> torch.Tensor:
        """Encode hypotheses using CLIP text encoder"""
        return self.encode_text(hypotheses)
    
    def compute_mean_hypothesis(
        self,
        dataloader,
        num_samples: int = 5000,
        device: str = None
    ) -> torch.Tensor:
        """Compute and cache global mean hypothesis embedding from dataset"""
        if device is None:
            device = self.device
            
        self.eval()
        all_hypothesis_features = []
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if total >= num_samples:
                    break
                    
                hypotheses = batch['hypotheses']
                hypothesis_features = self.encode_hypotheses(hypotheses)
                hypothesis_norm = F.normalize(hypothesis_features, dim=-1)
                all_hypothesis_features.append(hypothesis_norm.cpu())
                total += len(hypotheses)
        
        all_features = torch.cat(all_hypothesis_features, dim=0)
        mean_hypothesis = all_features.mean(dim=0, keepdim=True)
        mean_hypothesis = F.normalize(mean_hypothesis, dim=-1)
        
        self._mean_hypothesis = mean_hypothesis.to(device)
        
        return self._mean_hypothesis
    
    def get_mean_hypothesis(self) -> Optional[torch.Tensor]:
        return self._mean_hypothesis
    
    def set_mean_hypothesis(self, mean_hypothesis: torch.Tensor):
        self._mean_hypothesis = mean_hypothesis.to(self.device)
    
    def forward(
        self,
        images: torch.Tensor,
        hypotheses: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with hypothesis injection"""
        vision_features = self.encode_vision(images)
        vision_norm = F.normalize(vision_features, dim=-1)
        
        hypothesis_features = self.encode_hypotheses(hypotheses)
        hypothesis_norm = F.normalize(hypothesis_features, dim=-1)
        
        combined = vision_norm + hypothesis_norm
        
        fused = combined + self.fusion_mlp(combined)
        fused = F.normalize(fused, dim=-1)
        
        logits = self.classifier(fused)
        
        return logits, fused
    
    def forward_vision_only(
        self,
        images: torch.Tensor,
        hypotheses: List[str],
        use_mean_baseline: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using only vision features"""
        vision_features = self.encode_vision(images)
        vision_norm = F.normalize(vision_features, dim=-1)
        
        if use_mean_baseline:
            if self._mean_hypothesis is not None:
                mean_hypothesis = self._mean_hypothesis
            else:
                import logging
                logging.getLogger(__name__).warning(
                    "Using batch-specific mean hypothesis. Call compute_mean_hypothesis() "
                    "before analysis for consistent baseline measurement."
                )
                hypothesis_features = self.encode_hypotheses(hypotheses)
                hypothesis_norm = F.normalize(hypothesis_features, dim=-1)
                mean_hypothesis = hypothesis_norm.mean(dim=0, keepdim=True)
            
            mean_hypothesis_batch = mean_hypothesis.expand(vision_norm.shape[0], -1)
            combined = vision_norm + mean_hypothesis_batch
            fused = combined + self.fusion_mlp(combined)
        else:
            fused = vision_norm + self.fusion_mlp(vision_norm)
        
        fused = F.normalize(fused, dim=-1)
        logits = self.classifier(fused)
        
        return logits, fused
    
    def forward_hypothesis_only(
        self,
        images: torch.Tensor,
        hypotheses: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using only hypothesis features"""
        hypothesis_features = self.encode_hypotheses(hypotheses)
        hypothesis_norm = F.normalize(hypothesis_features, dim=-1)
        
        fused = hypothesis_norm + self.fusion_mlp(hypothesis_norm)
        fused = F.normalize(fused, dim=-1)
        
        logits = self.classifier(fused)
        
        return logits, fused
    
    def compute_text_contribution(
        self,
        dataloader,
        device: str = None,
        num_samples: int = 1000
    ) -> Dict[str, float]:
        """Compute metrics quantifying hypothesis contribution"""
        if device is None:
            device = self.device
            
        self.eval()
        
        correct_full = 0
        correct_vision_mean_baseline = 0
        correct_vision_zero_baseline = 0
        correct_hypothesis_only = 0
        total = 0
        
        all_vision_features = []
        all_fused_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                if total >= num_samples:
                    break
                
                images = batch['images'].to(device)
                hypotheses = batch['hypotheses']
                labels = batch['labels'].to(device)
                batch_size = images.shape[0]
                
                logits, fused = self.forward(images, hypotheses)
                preds = logits.argmax(dim=-1)
                correct_full += (preds == labels).sum().item()
                
                logits_mean, _ = self.forward_vision_only(images, hypotheses, use_mean_baseline=True)
                preds_mean = logits_mean.argmax(dim=-1)
                correct_vision_mean_baseline += (preds_mean == labels).sum().item()
                
                logits_zero, _ = self.forward_vision_only(images, hypotheses, use_mean_baseline=False)
                preds_zero = logits_zero.argmax(dim=-1)
                correct_vision_zero_baseline += (preds_zero == labels).sum().item()
                
                logits_hyp, _ = self.forward_hypothesis_only(images, hypotheses)
                preds_hyp = logits_hyp.argmax(dim=-1)
                correct_hypothesis_only += (preds_hyp == labels).sum().item()
                
                vision_features = self.encode_vision(images)
                all_vision_features.append(F.normalize(vision_features, dim=-1).cpu())
                all_fused_features.append(F.normalize(fused, dim=-1).cpu())
                all_labels.append(labels.cpu())
                
                total += batch_size
        
        full_acc = correct_full / total if total > 0 else 0
        vision_mean_acc = correct_vision_mean_baseline / total if total > 0 else 0
        vision_zero_acc = correct_vision_zero_baseline / total if total > 0 else 0
        hyp_acc = correct_hypothesis_only / total if total > 0 else 0
        
        rsa_metrics = self._compute_rsa_metrics(
            torch.cat(all_vision_features, dim=0).numpy(),
            torch.cat(all_fused_features, dim=0).numpy(),
            torch.cat(all_labels, dim=0).numpy()
        )
        
        return {
            "full_model_accuracy": full_acc,
            "vision_only_accuracy_mean_baseline": vision_mean_acc,
            "text_contribution_mean_baseline": full_acc - vision_mean_acc,
            "vision_only_accuracy_zero_baseline": vision_zero_acc,
            "text_contribution_zero_baseline": full_acc - vision_zero_acc,
            "hypothesis_only_accuracy": hyp_acc,
            "rsa_vision_fused": rsa_metrics["rsa_correlation"],
            "vision_spread": rsa_metrics["vision_spread"],
            "fused_spread": rsa_metrics["fused_spread"],
            "num_samples": total
        }
    
    def _compute_rsa_metrics(
        self,
        vision_features: 'np.ndarray',
        fused_features: 'np.ndarray',
        labels: 'np.ndarray'
    ) -> Dict[str, float]:
        """Compute Representational Similarity Analysis metrics"""
        import numpy as np
        from scipy.stats import spearmanr
        from scipy.spatial.distance import pdist, squareform
        
        unique_classes = np.unique(labels)
        n_classes = len(unique_classes)
        
        if n_classes < 2:
            return {"rsa_correlation": float('nan'), "vision_spread": 0.0, "fused_spread": 0.0}
        
        vision_prototypes = np.zeros((n_classes, vision_features.shape[1]))
        fused_prototypes = np.zeros((n_classes, fused_features.shape[1]))
        
        for i, class_idx in enumerate(unique_classes):
            mask = labels == class_idx
            vision_prototypes[i] = vision_features[mask].mean(axis=0)
            fused_prototypes[i] = fused_features[mask].mean(axis=0)
        
        vision_var = np.var(vision_prototypes)
        fused_var = np.var(fused_prototypes)
        
        if vision_var < 1e-10 or fused_var < 1e-10:
            return {"rsa_correlation": float('nan'), "vision_spread": 0.0, "fused_spread": 0.0}
        
        try:
            rdm_vision = squareform(pdist(vision_prototypes, metric='correlation'))
            rdm_fused = squareform(pdist(fused_prototypes, metric='correlation'))
        except Exception:
            return {"rsa_correlation": float('nan'), "vision_spread": 0.0, "fused_spread": 0.0}
        
        upper_tri_idx = np.triu_indices(n_classes, k=1)
        rdm_vision_flat = rdm_vision[upper_tri_idx]
        rdm_fused_flat = rdm_fused[upper_tri_idx]
        
        if np.std(rdm_vision_flat) < 1e-10 or np.std(rdm_fused_flat) < 1e-10:
            return {
                "rsa_correlation": float('nan'),
                "vision_spread": float(rdm_vision_flat.mean()) if len(rdm_vision_flat) > 0 else 0.0,
                "fused_spread": float(rdm_fused_flat.mean()) if len(rdm_fused_flat) > 0 else 0.0
            }
        
        rsa_correlation, _ = spearmanr(rdm_vision_flat, rdm_fused_flat)
        
        return {
            "rsa_correlation": float(rsa_correlation) if not np.isnan(rsa_correlation) else float('nan'),
            "vision_spread": float(rdm_vision_flat.mean()) if len(rdm_vision_flat) > 0 else 0.0,
            "fused_spread": float(rdm_fused_flat.mean()) if len(rdm_fused_flat) > 0 else 0.0
        }
    
    def get_trainable_state_dict(self) -> Dict:
        """Get state dict of trainable components only"""
        import copy
        state_dict = {
            "fusion_mlp": copy.deepcopy(self.fusion_mlp.state_dict()),
            "classifier": copy.deepcopy(self.classifier.state_dict()),
            "log_temperature": self.log_temperature.data.clone()
        }
        if self._mean_hypothesis is not None:
            state_dict["mean_hypothesis"] = self._mean_hypothesis.data.clone()
        return state_dict
    
    def load_trainable_state_dict(self, state_dict: Dict):
        """Load state dict for trainable components"""
        self.fusion_mlp.load_state_dict(state_dict["fusion_mlp"])
        self.classifier.load_state_dict(state_dict["classifier"])
        if "log_temperature" in state_dict:
            self.log_temperature.data = state_dict["log_temperature"]
        if "mean_hypothesis" in state_dict:
            self._mean_hypothesis = state_dict["mean_hypothesis"].to(self.device)
    
    def save_checkpoint(self, path: str, extra_info: Optional[Dict] = None):
        """Save model checkpoint"""
        checkpoint = {
            "model_state_dict": self.get_trainable_state_dict(),
            "clip_model_name": self.clip_model_name,
            "num_labels": self.num_labels,
            "embed_dim": self.embed_dim,
            "fusion_hidden_dim": self.fusion_hidden_dim,
            "temperature": self.temperature,
            "lesion_status": self.get_lesion_status()
        }
        if extra_info:
            checkpoint.update(extra_info)
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str, device: Optional[str] = None):
        """Load model checkpoint"""
        device = device or self.device
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self.load_trainable_state_dict(checkpoint["model_state_dict"])
        return checkpoint
    
    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get list of trainable parameters for optimizer"""
        params = list(self.fusion_mlp.parameters())
        params.extend(list(self.classifier.parameters()))
        params.append(self.log_temperature)
        return params
    
    def count_parameters(self) -> Dict[str, int]:
        """Count parameters in each component"""
        return {
            "fusion_mlp": sum(p.numel() for p in self.fusion_mlp.parameters()),
            "classifier": sum(p.numel() for p in self.classifier.parameters()),
            "temperature": 1,
            "total_trainable": sum(p.numel() for p in self.get_trainable_parameters()),
            "clip_frozen": sum(p.numel() for p in self.clip_model.parameters())
        }
