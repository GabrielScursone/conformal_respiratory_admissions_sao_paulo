"""Reproducibility check of the archived forecasts: refits the ElasticNet core in the 30 folds and compares it with the archive.
Also measures the effect of the linear trend index (`time_idx`), which the archived pipeline holds at zero on forecast days.

usage: python forecaster/check_linear_core.py (about one minute)"""
import sys, os, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exante_walkforward import load_pipeline
warnings.filterwarnings("ignore")
arch = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forecasts", "archived.csv")
g = load_pipeline(); cfg, raw = g["CURATED_CFG"], g["load_raw_df"]()
y = raw["HOSPCIDX"].astype(float)
X = g["build_base_design_matrix"](y, raw.index, tuple(cfg["target_lags"]), tuple(cfg["roll_windows"]))
old = pd.read_csv(arch, parse_dates=["date"]).set_index("date")["baseline_improved"]
out = []
for f in g["make_folds_bymonths"](raw.index, g["TEST_START"], None, 2):
    tr = raw.index[raw.index <= f["train_end"]]; te = raw.index[(raw.index >= f["test_start"]) & (raw.index <= f["test_end"])]
    m, step = g["make_base_model"](cfg)
    m.fit(X.loc[tr], y.loc[tr].values, **{f"{step}__sample_weight": g["make_time_weights"](tr, 0.85, 1.20, 1.25)})
    Z = X.loc[te].copy(); Z["time_idx"] = 0.0
    out.append(pd.DataFrame({"y": y.loc[te], "archived": old.loc[te], "replay": np.clip(m.predict(Z), 0, None), "running_index": np.clip(m.predict(X.loc[te]), 0, None)}))
o = pd.concat(out); rmse = lambda q, c: np.sqrt(((q.y - q[c]) ** 2).mean())
print(f"{len(o)} days, largest difference between replay and archive: {(o.replay - o.archived).abs().max():.1e}")
for a, b in ((2018, 2022), (2019, 2022)):
    q = o[(o.index.year >= a) & (o.index.year <= b)]
    print(f"RMSE {a}-{b}: archived {rmse(q, 'archived'):.2f}, with a running index {rmse(q, 'running_index'):.2f}")
