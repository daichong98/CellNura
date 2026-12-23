"""Paired image bootstrap for macro F1."""
import numpy as np


def macro_counts(tp, gt, pred):
    denominator = gt + pred
    return float(np.divide(2 * tp, denominator, out=np.zeros(len(tp), dtype=float),
                           where=denominator > 0).mean())


def paired_bootstrap(base, opponent, iterations=10000, seed=42):
    """Per-fold real-class macro F1, then unweighted fold mean.

    Inputs contain aligned (TP,GT,pred) arrays, shape images x real classes x 3.
    Images, rather than nuclei, are resampled together for both fixed models.
    """
    if iterations < 1 or len(base) != len(opponent) or not base:
        raise ValueError("Invalid bootstrap input or iteration count")
    point_base, point_opponent = [], []
    for b, o in zip(base, opponent):
        if b.shape != o.shape or len(b) == 0:
            raise ValueError("Bootstrap models have different image universes")
        if not np.array_equal(b[:, :, 1], o[:, :, 1]):
            raise ValueError("Paired models must have identical per-image GT")
        point_base.append(macro_counts(*b.sum(0).T))
        point_opponent.append(macro_counts(*o.sum(0).T))
    point = float(np.mean(point_base) - np.mean(point_opponent))
    rng = np.random.RandomState(seed)
    deltas = np.empty(iterations, dtype=float)
    for t in range(iterations):
        fold_deltas = []
        for b, o in zip(base, opponent):
            idx = rng.randint(0, len(b), len(b))
            # Integer multiplicities preserve the exact randint experiment;
            # weighted integer sums avoid allocating three sampled count arrays.
            weights = np.bincount(idx, minlength=len(b)).astype(np.int64)
            bc = np.tensordot(weights, b, axes=(0, 0))
            oc = np.tensordot(weights, o, axes=(0, 0))
            fold_deltas.append(macro_counts(*bc.T) - macro_counts(*oc.T))
        deltas[t] = np.mean(fold_deltas)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"point_delta": point, "ci_low": float(low), "ci_high": float(high),
            "bootstrap_fraction_positive": float((deltas > 0).mean())}
