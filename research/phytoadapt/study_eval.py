"""Evaluate fixed, held-species ensembles. Field transfer uses no sorghum fitting."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_scores as sc
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.study_train import predict, split

REPORT = sm.ROOT / "reports/study"


def evaluate(info, y, forecasts, ranking, ensembles):
    scores = {}
    for name, pred in forecasts.items():
        scores[name] = {**sc.signed(pred, y), **sc.amplitude(np.abs(pred), y)}
    for name, pred in ranking.items():
        scores[name] = sc.amplitude(pred, y)
    for name, (pred, std) in ensembles.items():
        scores[name] = {**sc.signed(pred, y), **sc.amplitude(np.hypot(pred, std), y),
                        **sc.reliability(pred, std, y)}
        scores[name+"_abs_mu"] = sc.amplitude(np.abs(pred), y)
    return [dict(**info, n=len(y), method=k, **v) for k, v in scores.items()]


def macro(rows, fields):
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = tuple(r[f] for f in fields)
        for metric in ("rmse", "mae", "spearman", "top20", "spearman_abs", "low_rmse",
                       "high_rmse", "coverage90", "mean_width90"):
            if r.get(metric) is not None:
                buckets[k][metric].append(r[metric])
    return [dict(zip(fields, k), **{m: float(np.mean(v)) for m,v in b.items()}) for k,b in buckets.items()]


def write(folder, name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (folder/(name+".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_runs(run, data):
    meta = json.loads((run/"fits.json").read_text())
    if meta["cohort"] != sha256(sm.COHORT/"cohort.json") or meta["model"] != sha256(Path(sm.__file__)):
        raise ValueError("Model definition or panel changed")
    outputs = defaultdict(list)
    models = []
    expected = [(sp, m, s) for sp in sorted(data) for m in sm.MODES for s in sm.SEEDS]
    if [(r["held"],r["mode"],r["seed"]) for r in meta["fits"]] != expected:
        raise ValueError("Run set changed")
    for r in meta["fits"]:
        ckpt = run/(r["name"]+".pt")
        pred = run/(r["name"]+".npy")
        if sha256(pred) != r["prediction"] or sha256(ckpt) != r["checkpoint"]:
            raise ValueError("Checkpoint or prediction changed")
        arr = np.load(pred, allow_pickle=False)
        outputs[r["held"], r["mode"]].append(arr)
        if r["mode"] == "history":
            model = sm.StudySet("history")
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            models.append(model.eval())
            e = data[r["held"]][0]
            np.testing.assert_allclose(predict(model, e.history[:512]), arr[0,:512], atol=2e-5, rtol=1e-4)
    return meta, outputs, models


def field(models, data, folder):
    field_report = sm.ROOT / "reports/field_transfer.json"
    study = json.loads(field_report.read_text())["matched"]
    if len(study) != 72 or len({r["artifact"] for r in study}) != len(study):
        raise ValueError("Incomplete field records")
    refs = sc.fit_references([e for group in data.values() for e in group])
    rows, manifest = [], {}
    for r in study:
        file = sm.ROOT / "data/field_transfer" / r["artifact"]
        manifest[file.name] = sha256(file)
        with np.load(file, allow_pickle=False) as f:
            if list(f["years"]) != ["Year1","Year2","Year3"]:
                raise ValueError("Changed seasons")
            delta, se = f["response"].astype(np.float32), f["se"][:2].astype(np.float32)
        if not np.isfinite(delta).all() or not np.isfinite(se).any(0).all():
            raise ValueError("Invalid field response")
        np.testing.assert_allclose(np.sqrt(np.mean(delta[2]**2)), r["scores"]["zero"]["rmse"], rtol=1e-5)
        complete = bool(np.isfinite(se).all())
        se = np.where(np.isfinite(se), se, np.nanmean(se, 0))
        history = np.stack([sm.token(np.stack((delta[j], se[j]))[None], True) for j in range(2)], 1)
        ensemble = sc.ensemble(np.stack([predict(m, history) for m in models]))
        forecasts, ranking = sc.references(refs, sc.features(history))
        info = dict(context=file.stem, status=r["status"], complete_se=complete)
        rows.extend(evaluate(info, delta[2], forecasts, ranking, {"history":ensemble}))
    write(folder, "field", rows)
    write(folder, "field_summary", macro(rows, ["method"]) +
          macro([r for r in rows if r["complete_se"]], ["complete_se", "method"]) +
          macro(rows, ["status", "method"]))
    return dict(report=sha256(field_report), files=manifest)


def main(run, folder, with_field):
    data = sm.load_episodes()
    meta, outputs, models = load_runs(run, data)
    folder.mkdir(exist_ok=False, parents=True)
    rows, seeds = [], []
    for sp in sorted(data):
        train, test = split(data, sp)
        refs = sc.fit_references(train)
        for i, e in enumerate(test):
            forecasts, ranking = sc.references(refs, sc.features(e.history))
            fits = {name: np.stack([p[i] for p in outputs[sp, name]]) for name in sm.MODES}
            for panel, mask in (("all", np.ones(len(e.target), bool)), ("paired", e.dna.sum(1)>0)):
                info = dict(species=sp, source=e.source, tissue=e.tissue, panel=panel)
                ens = {}
                for name, pred in fits.items():
                    if name == "dna" and panel != "paired":
                        continue
                    ens[name] = sc.ensemble(pred[:,mask])
                    for seed, pair in zip(sm.SEEDS, pred[:,mask]):
                        seeds.append(dict(**info, seed=seed, method=name, **sc.signed(pair[:,0], e.target[mask]),
                                          **sc.amplitude(np.linalg.norm(pair, axis=1), e.target[mask])))
                order = np.random.default_rng(42).permutation(mask.sum())
                ens["permuted"] = tuple(a[order] for a in ens["history"])
                rows.extend(evaluate(info, e.target[mask], {k:v[mask] for k,v in forecasts.items()},
                                     {k:v[mask] for k,v in ranking.items()}, ens))
        print("scored", sp, flush=True)
    source = macro(rows, ["species","source","panel","method"])
    species = macro(source, ["species","panel","method"])
    write(folder, "episodes", rows)
    write(folder, "seeds", seeds)
    write(folder, "sources", source)
    write(folder, "species", species)
    write(folder, "summary", macro(species, ["panel","method"]))
    meta["evaluation"] = sha256(Path(__file__))
    meta["metrics"] = sha256(Path(sc.__file__))
    if with_field:
        meta["field"] = field(models, data, folder)
    (folder/"fits.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    (folder/"cohort.json").write_bytes((sm.COHORT/"cohort.json").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=REPORT)
    p.add_argument("--run", type=Path, default=sm.RUN)
    p.add_argument("--with-field", action="store_true")
    main(**vars(p.parse_args()))
