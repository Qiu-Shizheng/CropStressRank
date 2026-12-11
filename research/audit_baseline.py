from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("research/data/models/pasrga_drought"))
    p.add_argument("--output", type=Path, default=Path("research/reports/pasrga_compatibility.json"))
    args = p.parse_args()
    code = args.root / "inference.py"
    path = args.root / "drought_0.9986.pth"
    tree = ast.parse(code.read_text())
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a tensor-only state dictionary")
    weight = state["target_projector.0.weight"]
    info = {
        "source": "https://doi.org/10.5281/zenodo.17172764",
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
        "state_dict_tensors": len(state),
        "stored_tensor_elements": sum(value.numel() for value in state.values()),
        "required_input_dim": int(weight.shape[1]),
        "projection_dim": int(weight.shape[0]),
        "finite_tensor_values": all(torch.isfinite(value).all().item() for value in state.values()),
        "projector2_call_count": calls.count("self.target_projector2"),
        "projector3_call_count": calls.count("self.target_projector3"),
        "author_code_executed": False,
        "unsafe_pickle_loading_used": False,
        "performance_measured": False,
        "remaining": ["Verify the exact ESM checkpoint, layer and token pooling", "Generate compatible embeddings without zero-padding or duplicating features", "Audit source/species overlap", "Replicate released forward behavior and document deviations", "Calibrate thresholds on development data only"],
    }
    args.output.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
