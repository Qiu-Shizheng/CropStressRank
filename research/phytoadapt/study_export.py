"""Export data-only NumPy weights and replay a complete withheld study."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_predict as api
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.study_scores import ensemble


def main():
    dest = api.BUNDLE
    meta = json.loads((sm.RUN/"fits.json").read_text())
    if meta["cohort"] != sha256(sm.COHORT/"cohort.json") or meta["model"] != sha256(Path(sm.__file__)):
        raise ValueError("Inputs changed")
    dest.mkdir(exist_ok=False)
    weights = {}
    truth = []
    for r in meta["fits"]:
        if r["mode"] != "history":
            continue
        file = sm.RUN/(r["name"]+".pt")
        if sha256(file) != r["checkpoint"]:
            raise ValueError("Model changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        out = dest/(file.stem+".npz")
        np.savez_compressed(out, **{k:v.numpy() for k,v in state.items()})
        weights[out.name] = sha256(out)
        if r["held"] == "maize":
            pred = file.with_suffix(".npy")
            if sha256(pred) != r["prediction"]:
                raise ValueError("Predictions changed")
            truth.append(np.load(pred, allow_pickle=False)[0])
    manifest = dict(model=meta["model"], fits=sha256(sm.RUN/"fits.json"), weights=weights)
    (dest/"training.json").write_bytes((sm.RUN/"fits.json").read_bytes())
    (dest/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    e = sm.load_episodes()["maize"][0]
    with np.load(sm.ROOT/"data/drought_panel/maize/matrix.npz", allow_pickle=False) as f:
        genes = f["genes"]
    observed = api.infer(e.history, "maize")
    mu, sigma = ensemble(np.stack(truth))
    expected = np.column_stack((mu, sigma, np.hypot(mu, sigma)))
    np.testing.assert_allclose(observed, expected, atol=2e-5, rtol=1e-4)
    ids = np.linspace(0, len(genes)-1, 50, dtype=int)
    path = dest/"history.csv"
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(api.FIELDS)
        for i in ids:
            for source, token in zip(e.support, e.history[i]):
                w.writerow([genes[i], source, *token])
    names, x = api.inputs(path, e.source)
    np.testing.assert_array_equal(x, e.history[ids])
    result = api.infer(x, "maize")
    np.testing.assert_allclose(result, expected[ids], atol=2e-5, rtol=1e-4)
    api.save(names, result, dest/"example.csv")
    print(e.source, e.tissue, len(genes), "max error", np.abs(observed - expected).max())


if __name__ == "__main__":
    main()
