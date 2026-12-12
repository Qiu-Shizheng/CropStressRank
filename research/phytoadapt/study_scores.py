"""Metrics and source-balanced reference predictors."""
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor


def features(history):
    d, se, spread, rms, same = history.transpose(2, 0, 1)
    weights = same / np.maximum(1., same.sum(1, keepdims=True))
    match = np.where(same.sum(1) > 0, (weights*d).sum(1), d.mean(1))
    return np.column_stack((d.mean(1), match, np.median(d, axis=1), d.std(1),
                            np.abs(d).mean(1), np.sqrt((d*d).mean(1)), se.mean(1), spread.mean(1),
                            d.min(1), d.max(1), same.mean(1), rms.mean(1),
                            (d/(rms+.1)).mean(1), np.sign(d).mean(1),
                            (d/(se+.1)).mean(1)))


def fit_references(train):
    gram = np.zeros((16, 16))
    rhs = np.zeros(16)
    rng = np.random.default_rng(42)
    sample = []
    for e in train:
        x = features(e.history)
        v = np.column_stack((x, np.ones(len(x))))
        gram += e.weight * (v.T @ v) / len(x)
        rhs += e.weight * (v.T @ e.target) / len(x)
        idx = rng.choice(len(x), round(e.weight * 50000), replace=False)
        sample.append(np.column_stack((x[idx], e.target[idx])))
    data = np.concatenate(sample)
    trees = [HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, learning_rate=.06,
                                           l2_regularization=1., early_stopping=False, random_state=42)
             .fit(data[:, :-1], response) for response in (data[:, -1], np.abs(data[:, -1]))]
    return rhs[0] / gram[0, 0], np.linalg.solve(gram + .001*np.eye(len(rhs)), rhs), trees


def references(fit, x):
    slope, beta, trees = fit
    out = {"zero": np.zeros(len(x)), "mean": x[:, 0], "tissue": x[:, 1], "median": x[:, 2],
           "shrink": x[:, 0]*slope, "ridge": x@beta[:-1]+beta[-1], "trees": trees[0].predict(x)}
    scores = {"history_rms": x[:, 5], "history_se": x[:, 6], "trees_abs": trees[1].predict(x)}
    return out, scores


def spearman(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def fractional_top(x, count):
    threshold = np.partition(x, len(x)-count)[len(x)-count]
    above, ties = x > threshold, x == threshold
    return above.astype(float) + ties * ((count-above.sum()) / ties.sum())


def signed(pred, y):
    residual = pred.astype(float)-y
    return dict(rmse=float(np.sqrt(np.mean(residual**2))), mae=float(np.mean(np.abs(residual))),
                spearman=spearman(pred, y))


def amplitude(priority, y):
    count = int(np.ceil(.2*len(y)))
    truth = fractional_top(np.abs(y), count)
    return dict(top20=float(fractional_top(priority, count) @ truth / count),
                spearman_abs=spearman(priority, np.abs(y)))


def ensemble(pred):
    mu = pred[:, :, 0].mean(0)
    var = np.square(pred[:, :, 1]).mean(0) + pred[:, :, 0].var(0)
    return mu, np.sqrt(var)


def reliability(mu, std, y):
    low = fractional_top(-std, len(std)//2)
    residual2 = np.square(y - mu)
    return dict(low_rmse=float(np.sqrt(low@residual2 / low.sum())),
                high_rmse=float(np.sqrt((1-low)@residual2 / (1-low).sum())),
                coverage90=float((np.abs(y - mu) <= 1.644854*std).mean()),
                mean_width90=float((3.289708*std).mean()))
