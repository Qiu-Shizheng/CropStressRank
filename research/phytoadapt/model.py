from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class PhytoAdaptConfig:
    width: int = 256
    heads: int = 8
    layers: int = 4
    slots: int = 32
    dna_patch: int = 16
    protein_patch: int = 4
    context_dim: int = 16
    intervention_dim: int = 4
    regulatory_outputs: int = 2
    stresses: int = 6
    dropout: float = 0.1
    multiscale: bool = True
    interaction: bool = True
    condition_readback: bool = True

    def __post_init__(self):
        for key in ("width", "heads", "layers", "slots", "dna_patch", "protein_patch", "context_dim", "intervention_dim", "regulatory_outputs", "stresses"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.width % self.heads or self.width % 2 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid attention width or dropout")


def positions(length, width, device, right_aligned):
    offset = length - 1 if right_aligned else 0
    location = torch.arange(length, device=device, dtype=torch.float32) - offset
    frequency = torch.exp(torch.arange(0, width, 2, device=device).float() * (-math.log(10000.) / width))
    phase = location[:, None] * frequency[None]
    return torch.cat([phase.sin(), phase.cos()], -1)


class SequenceStem(nn.Module):
    def __init__(self, alphabet, width, patch, kernels, right_aligned):
        super().__init__()
        self.patch = patch
        self.alphabet = alphabet
        self.right_aligned = right_aligned
        self.embedding = nn.Embedding(alphabet, 32, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(32, width, kernel, padding=kernel // 2) for kernel in kernels)
        self.norm = nn.LayerNorm(width)
        self.null = nn.Parameter(torch.randn(1, 1, width) * 0.02)

    def forward(self, sequence):
        if sequence.ndim != 2 or sequence.shape[1] % self.patch or not sequence.shape[1]:
            raise ValueError("Sequence length must be a nonzero multiple of its patch size")
        if sequence.dtype != torch.long or sequence.min() < 0 or sequence.max() >= self.alphabet:
            raise ValueError("Invalid sequence token")
        valid = sequence.ne(0)
        observed = valid.any(1)
        embedded = self.embedding(sequence).transpose(1, 2)
        features = sum(F.gelu(conv(embedded)) for conv in self.filters) / math.sqrt(len(self.filters))
        features = features * valid[:, None]
        counts = F.avg_pool1d(valid[:, None].float(), self.patch).clamp_min(1 / self.patch)
        pooled = F.avg_pool1d(features, self.patch) / counts
        tokens = self.norm(pooled.transpose(1, 2))
        missing = ~valid.reshape(sequence.shape[0], -1, self.patch).any(-1)
        tokens = tokens + positions(tokens.shape[1], tokens.shape[2], tokens.device, self.right_aligned).to(tokens.dtype)[None]
        tokens = tokens.masked_fill(missing[..., None], 0)
        memory = torch.cat([tokens, self.null.expand(sequence.shape[0], -1, -1)], 1)
        memory_missing = torch.cat([missing, observed[:, None]], 1)
        return tokens, memory, memory_missing, observed


class ProgramBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.query_norm = nn.LayerNorm(d)
        self.dna_attention = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
        self.protein_attention = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, 2))
        self.product = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)) if cfg.interaction else None
        self.mix = nn.TransformerEncoderLayer(d, cfg.heads, d * 4, cfg.dropout, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, slots, dna, protein, dna_missing, protein_missing, present):
        query = self.query_norm(slots)
        cis = self.dna_attention(query, dna, dna, key_padding_mask=dna_missing, need_weights=False)[0]
        coding = self.protein_attention(query, protein, protein, key_padding_mask=protein_missing, need_weights=False)[0]
        gate = self.gate(torch.cat([query, cis, coding], -1))
        weights = gate.masked_fill(~present[:, None, :], float("-inf")).softmax(-1)
        change = weights[..., :1] * cis + weights[..., 1:] * coding
        if self.product is not None:
            change = change + self.product(cis * coding) * present.all(-1)[:, None, None]
        return self.mix(slots + change), weights


class ConditionOperator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.context_dim = cfg.context_dim
        self.query = nn.Sequential(nn.Linear(cfg.context_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.keys = nn.Linear(d, d)
        self.values = nn.Linear(d, d)
        self.readout = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, cfg.regulatory_outputs))
        self.action = nn.Linear(cfg.intervention_dim, d)
        self.phenotype = nn.Sequential(nn.Linear(d * 3, d), nn.SiLU(), nn.Linear(d, 1))
        self.readback = nn.MultiheadAttention(d, cfg.heads, batch_first=True) if cfg.condition_readback else None
        self.readback_norm = nn.LayerNorm(d)

    def state(self, slots, context, memory=None, memory_missing=None):
        if context.ndim != 2 or context.shape != (len(slots), self.context_dim) or not torch.isfinite(context).all():
            raise ValueError("Finite, schema-aligned condition vectors are required")
        query = self.query(context)
        conditioned = slots
        if self.readback is not None:
            if memory is None or memory_missing is None:
                raise ValueError("Condition-guided readback requires sequence memory")
            request = self.readback_norm(slots + query[:, None])
            conditioned = slots + self.readback(request, memory, memory, key_padding_mask=memory_missing, need_weights=False)[0]
        weights = torch.einsum("bd,bsd->bs", query, self.keys(conditioned)) / math.sqrt(slots.shape[-1])
        weights = weights.softmax(-1)
        regulatory = torch.einsum("bs,bsd->bd", weights, self.values(conditioned))
        return regulatory, query, weights

    def forward(self, slots, control, treatment, intervention=None, memory=None, memory_missing=None):
        base, q0, w0 = self.state(slots, control, memory, memory_missing)
        stress, q1, w1 = self.state(slots, treatment, memory, memory_missing)
        y0 = self.readout(torch.cat([base, q0], -1))
        y1 = self.readout(torch.cat([stress, q1], -1))
        result = {"control_state": y0, "treatment_state": y1, "regulatory_delta": y1 - y0, "control_routes": w0, "treatment_routes": w1}
        if intervention is not None:
            if intervention.shape != (len(slots), self.action.in_features) or not torch.isfinite(intervention).all():
                raise ValueError("Finite, schema-aligned intervention vectors are required")
            action = self.action(intervention)
            reference = self.action(torch.zeros_like(intervention))
            def endpoint(state, query, value):
                return self.phenotype(torch.cat([state, query, value], -1)).squeeze(-1)
            stressed_effect = endpoint(stress, q1, action) - endpoint(stress, q1, reference)
            control_effect = endpoint(base, q0, action) - endpoint(base, q0, reference)
            result["intervention_stress_interaction"] = stressed_effect - control_effect
        return result


class PhytoAdaptFM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.width
        self.dna_stem = SequenceStem(7, d, config.dna_patch, (7, 15, 31) if config.multiscale else (15,), True)
        self.protein_stem = SequenceStem(23, d, config.protein_patch, (3, 7, 15) if config.multiscale else (7,), False)
        self.programs = nn.Parameter(torch.randn(1, config.slots, d) * 0.02)
        self.blocks = nn.ModuleList(ProgramBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.dna_decode = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.protein_decode = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.base_head = nn.Linear(d, config.dna_patch * 4)
        self.residue_head = nn.Linear(d, config.protein_patch * 20)
        self.function_head = nn.Linear(d, 1)
        self.stress_head = nn.Linear(d, config.stresses)
        self.conditions = ConditionOperator(config)

    def encode(self, dna, protein):
        if len(dna) != len(protein):
            raise ValueError("DNA and protein batch sizes differ")
        dna_tokens, dna_memory, dna_missing, dna_present = self.dna_stem(dna)
        protein_tokens, protein_memory, protein_missing, protein_present = self.protein_stem(protein)
        present = torch.stack([dna_present, protein_present], -1)
        if not present.any(-1).all():
            raise ValueError("Every example requires at least one observed modality")
        programs = self.programs.expand(len(dna), -1, -1)
        gates = []
        for block in self.blocks:
            programs, gate = block(programs, dna_memory, protein_memory, dna_missing, protein_missing, present)
            gates.append(gate)
        memory = torch.cat([dna_memory, protein_memory], 1)
        memory_missing = torch.cat([dna_missing, protein_missing], 1)
        return self.norm(programs), dna_tokens, protein_tokens, torch.stack(gates), memory, memory_missing

    def forward(self, dna, protein, control=None, treatment=None, intervention=None, reconstruct=True):
        programs, dna_tokens, protein_tokens, gates, memory, memory_missing = self.encode(dna, protein)
        embedding = programs.mean(1)
        output = {"embedding": embedding, "programs": programs, "modality_routes": gates, "functional_logits": self.function_head(embedding).squeeze(-1), "stress_logits": self.stress_head(embedding)}
        if reconstruct:
            decoded_dna = dna_tokens + self.dna_decode(dna_tokens, programs, programs, need_weights=False)[0]
            decoded_protein = protein_tokens + self.protein_decode(protein_tokens, programs, programs, need_weights=False)[0]
            output["base_logits"] = self.base_head(decoded_dna).reshape(len(dna), dna.shape[1], 4)
            output["residue_logits"] = self.residue_head(decoded_protein).reshape(len(protein), protein.shape[1], 20)
        if (control is None) != (treatment is None):
            raise ValueError("Control and treatment must be supplied together")
        if control is not None:
            output.update(self.conditions(programs, control, treatment, intervention, memory, memory_missing))
        elif intervention is not None:
            raise ValueError("An intervention requires matched environmental contexts")
        return output

    def allele_interaction(self, reference_dna, alternative_dna, protein, control, treatment):
        if self.training:
            raise ValueError("Allele comparison requires deterministic evaluation mode")
        reference = self(reference_dna, protein, control, treatment, reconstruct=False)
        alternative = self(alternative_dna, protein, control, treatment, reconstruct=False)
        return alternative["regulatory_delta"] - reference["regulatory_delta"]
