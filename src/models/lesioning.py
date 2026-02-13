"""Shared lesioning utilities for vision encoder attention heads"""

from typing import Set


class AttentionLesionHook:
    """Hook to zero out specific attention head outputs during forward pass"""
    
    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, lesioned_heads: Set[int]):
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.lesioned_heads = lesioned_heads
        self.enabled = True
        
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            attn_output, attn_weights = output
        else:
            attn_output = output
            attn_weights = None
        
        if not self.enabled or not self.lesioned_heads:
            return output
        
        seq_len, batch, embed_dim = attn_output.shape
        attn_output = attn_output.clone()
        output_reshaped = attn_output.view(seq_len, batch, self.num_heads, self.head_dim)
        
        for head_idx in self.lesioned_heads:
            if 0 <= head_idx < self.num_heads:
                output_reshaped[:, :, head_idx, :] = 0.0
        
        modified_output = output_reshaped.view(seq_len, batch, embed_dim)
        
        if attn_weights is not None:
            return (modified_output, attn_weights)
        return modified_output
