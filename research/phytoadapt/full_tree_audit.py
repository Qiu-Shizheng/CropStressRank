"""Budget sensitivity: all training genes, species/source balance and binary log loss."""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_repeat as sr
from research.phytoadapt import study_scores as sc
from research.phytoadapt.audit_homology import sha256
from research.phytoadapt.repeat_eval import features, panels, recall
from research.phytoadapt.study_eval import REPORT, macro, write
from research.phytoadapt.study_train import split


def main():
    raw = sm.load_episodes()
    data, quality = sr.repeat_inputs(raw)
    rows = []
    params = dict(learning_rate=.06, l2_regularization=1., max_iter=120, max_leaf_nodes=15,
                  random_state=42, early_stopping=False)
    for held in sorted(data):
        train, test = split(data, held)
        x = np.concatenate([features(e.history) for e in train])
        weights = np.concatenate([np.full(len(e.target),e.weight/len(e.target)) for e in train])
        weights /= weights.mean()
        labels = np.concatenate([e.target for e in train])
        # A tie at the exact cutoff would require fractional class weights.
        if not np.isin(labels, [0,1]).all():
            raise ValueError("Non-binary rank target")
        clf = HistGradientBoostingClassifier(**params).fit(x, labels, sample_weight=weights)
        reg = HistGradientBoostingRegressor(**params).fit(x, labels, sample_weight=weights)
        signed, _ = split(raw, held)
        abs_y = np.abs(np.concatenate([e.target for e in signed]))
        amplitude = HistGradientBoostingRegressor(**params).fit(x[:,:15], abs_y, sample_weight=weights)
        print(held,len(x),flush=True)
        for i, e in enumerate(test):
            feat = features(e.history)
            scores = {"trees_log":clf.predict_proba(feat)[:,1],"trees_mse":reg.predict(feat),
                      "trees_abs_full":amplitude.predict(feat[:,:15])}
            truths = {"observed":np.abs(raw[held][i].target), "product":quality[held,e.source,e.tissue]}
            for panel,strata in panels(e.history[:,:,5].mean(1)).items():
                for name, score in scores.items():
                    for endpoint,y in truths.items():
                        rows.append(dict(species=held,source=e.source,tissue=e.tissue,method=name,
                                         panel=panel,endpoint=endpoint,top20=recall(score,y,strata)))
    fields = ["panel","endpoint","method"]
    sources = macro(rows, ["species","source",*fields])
    species = macro(sources, ["species",*fields])
    write(REPORT, "full_trees_episodes", rows)
    write(REPORT, "full_trees_sources", sources)
    write(REPORT, "full_trees_species", species)
    write(REPORT, "full_trees", macro(species,fields))
    info = dict(cohort=sha256(sm.COHORT/"cohort.json"), code=sha256(Path(__file__)), params=params)
    (REPORT/"full_trees.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    main()
