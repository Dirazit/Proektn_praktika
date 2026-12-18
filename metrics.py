"""Бинарная классификация. Положительный класс — закрытый глаз."""

import numpy as np


def metrics(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    preds = np.asarray(scores) >= threshold
    tn = int((~y & ~preds).sum())
    fp = int((~y & preds).sum())
    fn = int((y & ~preds).sum())
    tp = int((y & preds).sum())
    return {
        "accuracy": (tp + tn) / max(1, len(y)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def best_threshold(y, scores):
    options = [(i / 100, metrics(y, scores, i / 100)) for i in range(10, 91, 2)]
    return max(options, key=lambda pair: (pair[1]["f1"], -abs(pair[0] - 0.5)))
