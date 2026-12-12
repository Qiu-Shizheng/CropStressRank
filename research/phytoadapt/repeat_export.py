"""Export RepeatSet and replay both models from the public panel."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt import public_history
from research.phytoadapt import study_model as sm
from research.phytoadapt import study_predict as api
from research.phytoadapt import study_repeat as sr
from research.phytoadapt.audit_homology import sha256


def main(run, tpm):
    meta = json.loads((run/"fits.json").read_text())
    if (meta["cohort"] != sha256(sm.COHORT/"cohort.json") or meta["dependency"] != sha256(Path(sm.__file__))
            or meta["trainer"] != sha256(Path(sr.__file__))):
        raise ValueError("Inputs changed")
    weights, truth = {}, []
    for r in meta["fits"]:
        if r["mode"] != "repeat":
            continue
        checkpoint = run/(r["name"]+".pt")
        if sha256(checkpoint) != r["checkpoint"]:
            raise ValueError("Checkpoint changed")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        out = api.BUNDLE/(checkpoint.stem+".npz")
        with out.open("xb") as f:
            np.savez_compressed(f, **{k:v.numpy() for k,v in state.items()})
        weights[out.name] = sha256(out)
        if r["held"] == "maize":
            path = checkpoint.with_suffix(".npy")
            if sha256(path) != r["prediction"]:
                raise ValueError("Prediction changed")
            truth.append(np.load(path, allow_pickle=False)[0])
    manifest = dict(trainer=meta["trainer"], cohort=meta["cohort"], weights=weights)
    (api.BUNDLE/"repeat.json").write_text(json.dumps(manifest, indent=2)+"\n")
    genes, x, sources = public_history.build("maize", "PRJEB31651", "leaf", tpm)
    dataset, _ = sr.repeat_inputs(sm.load_episodes())
    e = dataset["maize"][0]
    assert e.source == "PRJEB31651" and e.tissue == "leaf" and tuple(sources) == e.support
    result = api.infer(x, "maize")
    print("full panel",len(genes),"max error",np.abs(result[:,3]-np.mean(truth,0)).max())
    np.testing.assert_allclose(x, e.history, atol=2.e-5, rtol=1.e-4)
    np.testing.assert_allclose(result[:,3], np.mean(truth,0), atol=2.e-5)
    np.testing.assert_allclose(result[:,:3], api.infer(e.history[:,:,:5],"maize"), atol=2.e-5)
    path = api.BUNDLE/"extended.csv"
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(api.EXPANDED)
        for i in np.linspace(0,len(genes)-1,50,dtype=int):
            for name, token in zip(sources, x[i]):
                w.writerow([genes[i], name, *token])
    ids, subset = api.inputs(path, "PRJEB31651")
    api.save(ids, api.infer(subset,"maize"), api.BUNDLE/"extended_example.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("tpm", type=Path)
    main(**vars(p.parse_args()))
