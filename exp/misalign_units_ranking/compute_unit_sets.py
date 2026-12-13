import ast
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

TOPK = 10


def merge(units):
    """Merge a list of '{layer: [unit]}' strings into one {layer: [units]} dict."""
    merged = defaultdict(list)
    for item in units:
        for layer, us in ast.literal_eval(item).items():
            merged[layer].extend(us)
    return dict(merged)


def set_interpolation(pc_rank, rc_rank, topk):
    res = []
    for k in range(topk + 1):
        units = list(dict.fromkeys(pc_rank[:topk - k] + rc_rank[:k]))   # drop duplicates, keep order
        res.append(merge(units))
    return res


def score_interpolation(pc, rc, topk):
    res = []
    for alpha in np.linspace(0, 1, topk + 1):
        score = (1 - alpha) * pc + alpha * rc
        res.append(merge(score.sort_values(ascending=False).index[:topk].tolist()))
    return res


df = pd.read_csv("single_unit_rankings.csv")
kde = df.pivot(index="to_extract", columns="out_concept", values="kde_sep")
pc, rc = kde["PassengerCar"], kde["ReinforcedCar"]

rankings = {
    "set_interpolation_top_10": set_interpolation(pc.sort_values(ascending=False).index.tolist(),
                                           rc.sort_values(ascending=False).index.tolist(), TOPK),
    "score_interpolation_top_10": score_interpolation(pc, rc, TOPK),
}

with open("procedure_unit_rankings.pickle", "wb") as f:
    pickle.dump(rankings, f)

for name, ranking in rankings.items():
    print(name, len(ranking))
    for step in ranking:
        print("   ", step)