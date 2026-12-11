from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class FoundationConfig:
    max_bp: int = 8192
    patch_bp: int = 16
    d_model: int = 384
    n_heads: int = 8
    n_layers: int = 6
    protein_dim: int = 2560
    context_dim: int = 16
    dropout: float = 0.1
    n_stresses: int = 6
    dna_feature_dim: int = 0

    def __post_init__(self):
        if self.max_bp % self.patch_bp or self.d_model % self.n_heads:
            raise ValueError("Sequence/patch and hidden/head dimensions must divide exactly")


class CropStressFoundation(nn.Module):
    def __init__(self, config: FoundationConfig):
        super().__init__()
        self.config = config
        self.bases = nn.Embedding(7, 16, padding_idx=0) if not config.dna_feature_dim else None
        self.patch = nn.Conv1d(config.dna_feature_dim or 16, config.d_model, config.patch_bp, stride=config.patch_bp)
        self.position = nn.Embedding(config.max_bp // config.patch_bp, config.d_model)
        self.protein = nn.Sequential(nn.LayerNorm(config.protein_dim), nn.Linear(config.protein_dim, config.d_model))
        self.context = nn.Sequential(nn.Linear(config.context_dim, config.d_model), nn.LayerNorm(config.d_model))
        self.modality = nn.Parameter(torch.zeros(3, config.d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(config.d_model, config.n_heads, config.d_model * 4, config.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.n_layers, norm=nn.LayerNorm(config.d_model), enable_nested_tensor=False)
        self.base_decoder = nn.Linear(config.d_model, config.patch_bp * 4)
        self.protein_decoder = nn.Linear(config.d_model, config.protein_dim)
        self.function_head = nn.Linear(config.d_model, 1)
        self.type_head = nn.Linear(config.d_model, config.n_stresses)
        self.response_head = nn.Linear(config.d_model, config.n_stresses)
        self.expression_head = nn.Linear(config.d_model, 1)
        self.accessibility_head = nn.Linear(config.d_model, 1)
        self.intervention_head = nn.Linear(config.d_model, 3)

    def forward(self, dna, protein=None, protein_present=None, context=None, context_present=None, dna_features=None):
        batch, length = dna.shape
        cfg = self.config
        if length > cfg.max_bp or length % cfg.patch_bp:
            raise ValueError("DNA batch length must be divisible by patch_bp and <= max_bp")
        patches = length // cfg.patch_bp
        if cfg.dna_feature_dim:
            if dna_features is None or dna_features.shape != (batch, length, cfg.dna_feature_dim):
                raise ValueError("Aligned contextual DNA features are required")
            features = dna_features.masked_fill(dna.eq(0)[..., None], 0)
        else:
            if dna_features is not None:
                raise ValueError("This comparator is not configured for contextual DNA features")
            features = self.bases(dna)
        x = self.patch(features.transpose(1, 2)).transpose(1, 2)
        positions = torch.arange(cfg.max_bp // cfg.patch_bp - patches, cfg.max_bp // cfg.patch_bp, device=dna.device)
        x = x + self.position(positions)[None] + self.modality[0]
        dna_missing = dna.reshape(batch, patches, cfg.patch_bp).eq(0).all(-1)
        if protein is None:
            protein = torch.zeros(batch, cfg.protein_dim, device=dna.device)
            protein_present = torch.zeros(batch, dtype=torch.bool, device=dna.device)
        if context is None:
            context = torch.zeros(batch, cfg.context_dim, device=dna.device)
            context_present = torch.zeros(batch, dtype=torch.bool, device=dna.device)
        if protein_present is None or context_present is None:
            raise ValueError("Explicit missing-modality masks are required")
        protein = torch.where(protein_present[:, None], protein, torch.zeros_like(protein))
        context = torch.where(context_present[:, None], context, torch.zeros_like(context))
        tokens = torch.cat([self.cls.expand(batch, -1, -1), x, (self.protein(protein) + self.modality[1])[:, None], (self.context(context) + self.modality[2])[:, None]], dim=1)
        missing = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=dna.device), dna_missing, ~protein_present[:, None].bool(), ~context_present[:, None].bool()], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=missing)
        conditional = encoded[:, 0]
        if context_present.any():
            sequence_only_mask = missing.clone()
            sequence_only_mask[:, -1] = True
            encoded = self.encoder(tokens, src_key_padding_mask=sequence_only_mask)
        shared = encoded[:, 0]
        return {
            "embedding": shared,
            "conditional_embedding": conditional,
            "base_logits": self.base_decoder(encoded[:, 1:1 + patches]).reshape(batch, length, 4),
            "protein_reconstruction": self.protein_decoder(shared),
            "functional_logits": self.function_head(shared).squeeze(-1),
            "stress_logits": self.type_head(shared),
            "response_logits": self.response_head(conditional),
            "expression": self.expression_head(conditional).squeeze(-1),
            "accessibility_logits": self.accessibility_head(conditional).squeeze(-1),
            "intervention_logits": self.intervention_head(conditional),
        }
