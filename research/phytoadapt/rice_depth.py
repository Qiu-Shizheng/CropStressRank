"""Control-only depth sensitivity on exactly the same common-gene panel."""
import json
from pathlib import Path

import numpy as np

from research.phytoadapt.audit_homology import sha256

ROOT = Path(__file__).resolve().parents[1]


def inspect(folder):
    report = json.loads((folder/"report.json").read_text())
    controls = sorted({item["control_index"] for pairs in report["pairs"] for item in pairs})
    if len(controls) != 3:
        raise ValueError("Missing water control")
    with np.load(folder/"population.npz",allow_pickle=False) as data:
        depth = data["counts"][controls].mean(0)
        delta, labels, conditions = data["delta"],data["labels"],data["conditions"]
    result = {"worker":sha256(Path(__file__)), "scope":"Three water controls reused for depth and contrasts",
              "thresholds":[0,1,10,50], "correlations":{}}
    for j,label in enumerate(labels):
        result["correlations"][label] = {}
        for minimum in result["thresholds"]:
            included = depth[:,j] >= minimum
            values = {}
            for i,condition in enumerate(conditions):
                a,b = delta[i,:,:,j][:,included]
                values[condition] = float(np.corrcoef(a,b)[0,1]) if len(a)>1 and min(np.ptp(a),np.ptp(b))>0 else None
                if minimum == 0 and not np.isclose(values[condition],report["replicate_correlation"][label][condition]["pearson"]):
                    raise ValueError("Changed all-gene benchmark")
            result["correlations"][label][minimum] = dict(n=int(included.sum()), pearson=values)
    for minimum in result["thresholds"]:
        subset = [result["correlations"][lab][minimum] for lab in labels[:14]]
        print(minimum,min(r["n"] for r in subset), max(r["n"] for r in subset),
              [round(float(np.median([r["pearson"][cond] for r in subset if r["pearson"][cond] is not None])),4)
               for cond in conditions])
    (folder/"sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    inspect(ROOT/"data/rice_population_diagnostic_v1")
