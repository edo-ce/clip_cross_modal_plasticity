"""Unified Cross-Modal Integration Model for classification experiments"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from typing import Dict, List, Tuple, Optional, Set

from .lesioning import AttentionLesionHook


class CrossModalIntegrationModel(nn.Module):
    """Model for cross-modal plasticity experiments with lesionable vision encoder"""
    
    def __init__(
        self,
        clip_model_name: str = "ViT-B/32",
        num_classes: int = 100,
        fusion_hidden_dim: int = 512,
        dropout: float = 0.1,
        temperature: float = 0.07,
        device: str = "cuda",
        **kwargs
    ):
        super().__init__()
        
        self.clip_model_name = clip_model_name
        self.num_classes = num_classes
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
        
        self.text_injection_mode = kwargs.get('text_injection_mode', 'attention')
        self.attention_temperature = kwargs.get('attention_temperature', 0.1)
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim)
        )
        
        if self.text_injection_mode == "attention":
            self.vision_query_proj = nn.Linear(self.embed_dim, self.embed_dim)
        
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))
        
        self.lesioned_heads: Dict[int, Set[int]] = {i: set() for i in range(self.num_layers)}
        self.lesion_hooks: Dict[int, AttentionLesionHook] = {}
        self.hook_handles: List = []
        self._register_lesion_hooks()
        
        self.fusion_mlp = self.fusion_mlp.to(device)
        if self.text_injection_mode == "attention":
            self.vision_query_proj = self.vision_query_proj.to(device)
        
        self._init_weights()
        
        self._text_prototypes: Optional[torch.Tensor] = None
        self._mean_text_prototype: Optional[torch.Tensor] = None
        
    def _init_weights(self):
        for module in self.fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        if self.text_injection_mode == "attention":
            nn.init.xavier_uniform_(self.vision_query_proj.weight)
            nn.init.zeros_(self.vision_query_proj.bias)
    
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
    
    def encode_text(self, class_names: List[str], template: str = "a photo of a {}") -> torch.Tensor:
        """Encode class names to text prototypes using CLIP text encoder"""
        prompts = [template.format(name.replace("_", " ")) for name in class_names]
        text_tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features = F.normalize(text_features.float(), dim=-1)
        return text_features
    
    def compute_text_prototypes(
        self, 
        class_names: List[str],
        templates: Optional[List[str]] = None
    ) -> torch.Tensor:
        """Compute and cache text prototypes for classification"""
        if templates is None:
            templates = [
                "a photo of a {}",
                "a picture of a {}",
                "an image of a {}",
                "a photograph of a {}"
            ]
        
        all_features = []
        for template in templates:
            features = self.encode_text(class_names, template)
            all_features.append(features)
        
        prototypes = torch.stack(all_features).mean(dim=0)
        prototypes = F.normalize(prototypes, dim=-1)
        self._text_prototypes = prototypes
        
        self._mean_text_prototype = prototypes.mean(dim=0, keepdim=True)
        self._mean_text_prototype = F.normalize(self._mean_text_prototype, dim=-1)
        
        return prototypes
    
    def forward(
        self,
        images: torch.Tensor,
        text_prototypes: torch.Tensor,
        return_attention: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Forward pass with text injection"""
        batch_size = images.shape[0]
        text_norm = F.normalize(text_prototypes, dim=-1)
        
        vision_features = self.encode_vision(images)
        vision_norm = F.normalize(vision_features, dim=-1)
        
        attention_weights = None
        
        if self.text_injection_mode == "attention":
            vision_query = self.vision_query_proj(vision_norm)
            vision_query = F.normalize(vision_query, dim=-1)
            
            scores = (vision_query @ text_norm.T) / self.attention_temperature
            attention_weights = F.softmax(scores, dim=-1)
            
            attended_text = attention_weights @ text_norm
            combined = vision_norm + attended_text
            
        elif self.text_injection_mode == "similarity":
            similarity = (vision_norm @ text_norm.T) / self.attention_temperature
            attention_weights = F.softmax(similarity, dim=-1)
            weighted_text = attention_weights @ text_norm
            combined = vision_norm + weighted_text
            
        else:
            if self._mean_text_prototype is None:
                mean_text = text_prototypes.mean(dim=0, keepdim=True)
                mean_text = F.normalize(mean_text, dim=-1)
            else:
                mean_text = self._mean_text_prototype
            mean_text_batch = mean_text.expand(batch_size, -1)
            combined = vision_norm + mean_text_batch
        
        fused = combined + self.fusion_mlp(combined)
        fused = F.normalize(fused, dim=-1)
        
        temperature = torch.exp(self.log_temperature)
        logits = (fused @ text_norm.T) / temperature
        
        return logits, attention_weights, fused
    
    def forward_vision_only(
        self,
        images: torch.Tensor,
        text_prototypes: torch.Tensor,
        use_mean_baseline: bool = True
    ) -> torch.Tensor:
        """Forward pass using only vision features"""
        batch_size = images.shape[0]
        vision_features = self.encode_vision(images)
        vision_norm = F.normalize(vision_features, dim=-1)
        
        if use_mean_baseline:
            if self._mean_text_prototype is None:
                mean_text = text_prototypes.mean(dim=0, keepdim=True)
                mean_text = F.normalize(mean_text, dim=-1)
            else:
                mean_text = self._mean_text_prototype
            mean_text_batch = mean_text.expand(batch_size, -1)
            combined = vision_norm + mean_text_batch
            fused = combined + self.fusion_mlp(combined)
        else:
            fused = vision_norm + self.fusion_mlp(vision_norm)
        
        fused = F.normalize(fused, dim=-1)
        
        text_norm = F.normalize(text_prototypes, dim=-1)
        temperature = torch.exp(self.log_temperature)
        logits = (fused @ text_norm.T) / temperature
        
        return logits
    
    def forward_text_only(
        self,
        images: torch.Tensor,
        text_prototypes: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass using only text features"""
        batch_size = images.shape[0]
        
        if self._mean_text_prototype is None:
            mean_text = text_prototypes.mean(dim=0, keepdim=True)
            mean_text = F.normalize(mean_text, dim=-1)
        else:
            mean_text = self._mean_text_prototype
        
        mean_text_batch = mean_text.expand(batch_size, -1)
        
        fused = mean_text_batch + self.fusion_mlp(mean_text_batch)
        fused = F.normalize(fused, dim=-1)
        
        text_norm = F.normalize(text_prototypes, dim=-1)
        temperature = torch.exp(self.log_temperature)
        logits = (fused @ text_norm.T) / temperature
        
        return logits
    
    def compute_text_contribution(
        self,
        dataloader,
        text_prototypes: torch.Tensor,
        num_samples: int = 1000
    ) -> Dict[str, float]:
        """Compute metrics quantifying text encoder contribution"""
        self.eval()
        
        correct_full = 0
        correct_vision_mean = 0
        correct_vision_zero = 0
        total = 0
        
        all_vision_features = []
        all_fused_features = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in dataloader:
                if total >= num_samples:
                    break
                
                images = images.to(self.device)
                labels = labels.to(self.device)
                batch_size = images.shape[0]
                
                logits, _, fused = self.forward(images, text_prototypes)
                preds = logits.argmax(dim=-1)
                correct_full += (preds == labels).sum().item()
                
                logits_mean = self.forward_vision_only(images, text_prototypes, use_mean_baseline=True)
                preds_mean = logits_mean.argmax(dim=-1)
                correct_vision_mean += (preds_mean == labels).sum().item()
                
                logits_zero = self.forward_vision_only(images, text_prototypes, use_mean_baseline=False)
                preds_zero = logits_zero.argmax(dim=-1)
                correct_vision_zero += (preds_zero == labels).sum().item()
                
                vision_features = self.encode_vision(images)
                all_vision_features.append(F.normalize(vision_features, dim=-1).cpu())
                all_fused_features.append(F.normalize(fused, dim=-1).cpu())
                all_labels.append(labels.cpu())
                
                total += batch_size
        
        full_acc = correct_full / total if total > 0 else 0
        vision_mean_acc = correct_vision_mean / total if total > 0 else 0
        vision_zero_acc = correct_vision_zero / total if total > 0 else 0
        
        rsa_metrics = self._compute_rsa_metrics(
            torch.cat(all_vision_features, dim=0).numpy(),
            torch.cat(all_fused_features, dim=0).numpy(),
            torch.cat(all_labels, dim=0).numpy()
        )
        
        if self.text_injection_mode in ("attention", "similarity"):
            primary_vision_acc = vision_mean_acc
            primary_text_contrib = full_acc - vision_mean_acc
        else:
            primary_vision_acc = vision_zero_acc
            primary_text_contrib = full_acc - vision_zero_acc
        
        return {
            "full_model_accuracy": full_acc,
            "vision_only_accuracy": primary_vision_acc,
            "text_contribution_delta": primary_text_contrib,
            "vision_only_accuracy_mean_baseline": vision_mean_acc,
            "vision_only_accuracy_zero_baseline": vision_zero_acc,
            "text_contribution_mean_baseline": full_acc - vision_mean_acc,
            "text_contribution_zero_baseline": full_acc - vision_zero_acc,
            "rsa_vision_fused": rsa_metrics["rsa_correlation"],
            "vision_spread": rsa_metrics["vision_spread"],
            "fused_spread": rsa_metrics["fused_spread"],
            "text_injection_mode": self.text_injection_mode,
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
            "log_temperature": self.log_temperature.data.clone(),
            "text_injection_mode": self.text_injection_mode
        }
        if self.text_injection_mode == "attention":
            state_dict["vision_query_proj"] = copy.deepcopy(self.vision_query_proj.state_dict())
        return state_dict
    
    def load_trainable_state_dict(self, state_dict: Dict):
        """Load state dict for trainable components"""
        self.fusion_mlp.load_state_dict(state_dict["fusion_mlp"])
        if "log_temperature" in state_dict:
            self.log_temperature.data = state_dict["log_temperature"]
        if self.text_injection_mode == "attention" and "vision_query_proj" in state_dict:
            self.vision_query_proj.load_state_dict(state_dict["vision_query_proj"])
    
    def save_checkpoint(self, path: str, extra_info: Optional[Dict] = None):
        """Save model checkpoint"""
        checkpoint = {
            "model_state_dict": self.get_trainable_state_dict(),
            "clip_model_name": self.clip_model_name,
            "num_classes": self.num_classes,
            "embed_dim": self.embed_dim,
            "fusion_hidden_dim": self.fusion_hidden_dim,
            "temperature": self.temperature,
            "text_injection_mode": self.text_injection_mode,
            "lesion_status": self.get_lesion_status()
        }
        if self._text_prototypes is not None:
            checkpoint["text_prototypes"] = self._text_prototypes.cpu()
        if extra_info:
            checkpoint.update(extra_info)
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str, device: Optional[str] = None):
        """Load model checkpoint"""
        device = device or self.device
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self.load_trainable_state_dict(checkpoint["model_state_dict"])
        if "text_prototypes" in checkpoint:
            self._text_prototypes = checkpoint["text_prototypes"].to(device)
            self._mean_text_prototype = F.normalize(
                self._text_prototypes.mean(dim=0, keepdim=True), dim=-1
            )
        return checkpoint
    
    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get list of trainable parameters for optimizer"""
        params = list(self.fusion_mlp.parameters())
        params.append(self.log_temperature)
        if self.text_injection_mode == "attention":
            params.extend(list(self.vision_query_proj.parameters()))
        return params
    
    def count_parameters(self) -> Dict[str, int]:
        """Count parameters in each component"""
        counts = {
            "fusion_mlp": sum(p.numel() for p in self.fusion_mlp.parameters()),
            "temperature": 1,
        }
        if self.text_injection_mode == "attention":
            counts["vision_query_proj"] = sum(p.numel() for p in self.vision_query_proj.parameters())
        counts["total_trainable"] = sum(p.numel() for p in self.get_trainable_parameters())
        counts["clip_frozen"] = sum(p.numel() for p in self.clip_model.parameters())
        return counts
