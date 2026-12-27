"""Ex-ante replication of the walk-forward forecasts: the forecaster is run again, fold by fold, with every exposure lagged
by one day (`exog_known_lag_days = 1`), so that all inputs are known on the eve of the forecast day.

usage: python forecaster/exante_walkforward.py <out_dir> [lag] [workers] [folds, e.g. 1,15,30]

With lag = 0 the run reproduces forecasts/archived.csv and with lag = 1 it reproduces forecasts/exante.csv. Each fold is saved
as soon as it is finished, so an interrupted run continues where it stopped. The 30 folds take about two hours with two cores.
`pipeline_walkforward.py` is the script of the doctoral thesis; its data reader is replaced here by read_series()."""
import sys, os, glob, time, warnings
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.join(os.path.dirname(HERE), "data", "daily_series_2017_2022.csv")


def read_series():
    d = pd.read_csv(SERIES, parse_dates=["date"], float_precision="round_trip").set_index("date").sort_index()
    return d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))


def load_pipeline():
    src = os.path.join(HERE, "pipeline_walkforward.py")
    code = open(src, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:").replace("thread_count=-1", "thread_count=1")
    g = {"__name__": "pipeline", "__file__": src}
    exec(compile(code, src, "exec"), g)
    g["load_raw_df"] = read_series
    return g


def run_fold(a):
    out, lag, k = a
    p = os.path.join(out, f"fold_{k:02d}.csv")
    if os.path.exists(p): return k, 0.0
    g = load_pipeline(); raw = g["load_raw_df"]()
    cfg = dict(g["CURATED_CFG"]); cfg["exog_known_lag_days"] = lag
    fold = next(f for f in g["make_folds_bymonths"](raw.index, g["TEST_START"], None, 2) if f["fold"] == k)
    t = time.time(); r = g["run_walkforward_once"](raw, cfg, [fold], trial=None, out_dir=None, make_figs=False, mode="final")
    r["results_df"].to_csv(os.path.join(out, f"res_{k:02d}.csv"), index=False); r["pred_all"].to_csv(p)
    return k, time.time() - t


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    lag = int(sys.argv[2]) if len(sys.argv) > 2 else 1; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    folds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(1, 31))
    os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, s in ex.map(run_fold, [(out, lag, k) for k in folds]): print(f"fold {k} {s:.0f}s", flush=True)
    done = sorted(glob.glob(os.path.join(out, "fold_*.csv")))
    if len(done) == 30:
        d = pd.concat([pd.read_csv(f, index_col=0) for f in done]).sort_index()
        assert len(d) == 1826 and d.index.is_unique
        d.index.name = "date"; d.to_csv(os.path.join(out, f"walkforward_predictions_lag{lag}.csv")); print("joined", len(d), "days")
