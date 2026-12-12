"""Compare all methods on identical observed and split-product ranking targets."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_repeat as sr
from research.phytoadapt import study_scores as sc
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.study_eval import REPORT, load_runs, macro, write
from research.phytoadapt.study_train import split


def features(history):
    extra = history[:,:,5:]
    return np.column_stack((sc.features(history[:,:,:5]), extra.mean(1), extra.std(1),
                            np.median(extra, axis=1), extra.min(1), extra.max(1)))


def train_trees(train):
    rng = np.random.default_rng(42)
    rows = []
    for e in train:
        idx = rng.choice(len(e.target), round(e.weight*50000), replace=False)
        rows.append(np.column_stack((features(e.history[idx]), e.target[idx])))
    data = np.concatenate(rows)
    return HistGradientBoostingRegressor(random_state=42, learning_rate=.06, max_iter=120,
                                         l2_regularization=1., max_leaf_nodes=15, early_stopping=False).fit(
                                             data[:,:-1], data[:,-1])


def recall(score, truth, strata):
    hits = total = 0.
    for region in strata:
        n = int(np.ceil(region.sum()*.2))
        if n < 1:
            raise ValueError("Empty stratum")
        hits += np.dot(sc.fractional_top(score[region],n), sc.fractional_top(truth[region],n))
        total += n
    return float(hits/total)


def panels(level):
    expressed = level >= 1.
    parts = np.quantile(level[expressed], [.25,.5,.75])
    groups = np.searchsorted(parts, level)
    return {"all":[np.ones_like(expressed)], "expressed":[expressed],
            "within_level":[expressed & (groups == i) for i in range(4)]}


def main(run):
    raw = sm.load_episodes()
    data, quality = sr.repeat_inputs(raw)
    _, first, _ = load_runs(sm.RUN, raw)
    meta = json.loads((run/"fits.json").read_text())
    if (meta["cohort"] != sha256(sm.COHORT/"cohort.json") or meta["trainer"] != sha256(Path(sr.__file__))
            or meta["dependency"] != sha256(Path(sm.__file__))):
        raise ValueError("Source or training code changed")
    fits = {(r["held"],r["mode"],r["seed"]):r for r in meta["fits"]}
    if len(fits) != len(data)*len(sr.MODES)*len(sm.SEEDS) or len(fits) != len(meta["fits"]):
        raise ValueError("Incomplete grid")
    rows = []
    for held in sorted(data):
        train, test = split(data, held)
        trees = train_trees(train)
        ensemble = {}
        for mode in sr.MODES:
            all_preds = []
            for seed in sm.SEEDS:
                info = fits[held,mode,seed]
                file = run/(info["name"]+".npy")
                ckpt = run/(info["name"]+".pt")
                if sha256(file) != info["prediction"] or sha256(ckpt) != info["checkpoint"]:
                    raise ValueError("Inconsistent predictions")
                pred = np.load(file, allow_pickle=False)
                model = sr.RepeatSet(mode)
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                np.testing.assert_allclose(sr.predict(model.eval(), test[0].history[:512]), pred[0,:512], atol=1e-5)
                all_preds.append(pred)
            ensemble[mode] = np.mean(all_preds, 0)
        for i, e in enumerate(test):
            x = e.history
            level = x[:,:,5].mean(1)
            mu, std = sc.ensemble(np.stack([p[i] for p in first[held,"history"]]))
            scores = dict(history=np.hypot(mu, std), trees_repeat=trees.predict(features(x)),
                          average_product=x[:,:,6].mean(1), history_se=x[:,:,1].mean(1),
                          history_rms=np.sqrt((x[:,:,0]**2).mean(1)), level=level,
                          **{key:arr[i] for key, arr in ensemble.items()})
            truth = {"observed":np.abs(raw[held][i].target), "product":quality[held,e.source,e.tissue]}
            for panel, strata in panels(level).items():
                for endpoint, y in truth.items():
                    for name, pred in scores.items():
                        rows.append(dict(species=held,source=e.source,tissue=e.tissue,panel=panel,endpoint=endpoint,
                                         n=sum(int(s.sum()) for s in strata), method=name,top20=recall(pred,y,strata)))
        print("scored", held, flush=True)
    keys = ["panel","endpoint","method"]
    source = macro(rows, ["species","source",*keys])
    species = macro(source, ["species",*keys])
    write(REPORT, "replication_episodes", rows)
    write(REPORT, "replication_sources", source)
    write(REPORT, "replication_species", species)
    write(REPORT, "replication", macro(species, keys))
    meta["eval"] = sha256(Path(__file__))
    (REPORT/"replication_fits.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    main(**vars(parser.parse_args()))
