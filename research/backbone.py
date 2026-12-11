from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def load_verified_backbone(checkpoint: Path, manifest: Path):
    verified = set()
    for item in json.loads(manifest.read_text()):
        if item["resource"] == "plantcad2_small" and item["status"] == "downloaded_validated":
            path = checkpoint / item["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Checkpoint file changed after acquisition")
            verified.add(item["file"])
    actual = {path.name for path in checkpoint.iterdir() if path.suffix in {".json", ".py", ".bin"}}
    required = {"config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json"}
    if not actual <= verified or not required <= verified:
        raise ValueError("Incomplete acquisition manifest or unverified model source")
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    model, loading = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete pretrained backbone load")
    if set(loading.get("unexpected_keys", [])) - {"lm_head.complement_map", "lm_head.lm_head.weight"}:
        raise ValueError("Unrecognized checkpoint parameters")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval(), tokenizer, loading


class FrozenPlantDNA(nn.Module):
    def __init__(self, checkpoint: Path, manifest: Path):
        super().__init__()
        self.backbone, tokenizer, self.loading = load_verified_backbone(checkpoint, manifest)
        self.output_dim = self.backbone.config.d_model * (2 if self.backbone.config.rcps else 1)
        ids = [tokenizer.pad_token_id]
        for base in "ACGTN":
            tokens = tokenizer(base, add_special_tokens=False)["input_ids"]
            if len(tokens) != 1:
                raise ValueError("Backbone must use single-base tokens")
            ids.append(tokens[0])
        ids.append(tokenizer.mask_token_id)
        if any(value is None for value in ids):
            raise ValueError("Backbone lacks required mask or padding token")
        self.register_buffer("token_map", torch.tensor(ids, dtype=torch.long))

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, dna):
        if dna.ndim != 2 or dna.shape[1] > 8192:
            raise ValueError("Invalid PlantCAD2 sequence shape")
        outputs = torch.zeros(*dna.shape, self.output_dim, device=dna.device, dtype=next(self.backbone.parameters()).dtype)
        with torch.no_grad():
            for index, sequence in enumerate(dna):
                present = sequence.ne(0)
                if not present.any():
                    raise ValueError("Sequence contains only padding")
                start = int(present.nonzero()[0])
                if not present[start:].all():
                    raise ValueError("DNA must use contiguous left padding")
                tokens = self.token_map[sequence[start:]][None]
                hidden = self.backbone(input_ids=tokens, return_dict=True).last_hidden_state
                if hidden.shape != (1, len(sequence) - start, self.output_dim) or not torch.isfinite(hidden).all():
                    raise ValueError("Invalid backbone contextual features")
                outputs[index, start:] = hidden[0]
        return outputs
