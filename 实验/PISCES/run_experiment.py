"""Train and score regional PISCES corrections on a fixed temporal split."""

import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "数据准备"
sys.path.insert(0, str(DATA / ".deps"))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xarray as xr

SOURCE = DATA / "验证产物" / "西北太平洋月网格.nc"
RESULTS = ROOT / "results"
SPLITS = {"train": ("2002", "2014"), "validation": ("2015", "2019"), "test": ("2020", "2025")}
DRIVERS = ("sst", "mld", "sla", "no3", "si", "po4", "par")
FEATURES = ("log_pisces", "longitude", "latitude", "month_sin", "month_cos", *DRIVERS)
REGIONS = ("西缘带", "副热带外海", "中纬外海", "北部外海")
SEED = 20261115
EPS = 1e-4
OBS_COVERAGE = .50
SAMPLE_PER_STRATUM = 400
MAIN_MODELS = ("P0", "P1", "P2", "P3")
ABLATION = "P3_no_mld"


def dump(path, obj):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class Grid:
    def __init__(self, ds):
        self.lat = ds.latitude.to_numpy().astype("float64")
        self.lon = ds.longitude.to_numpy().astype("float64")
        self.shape = (len(self.lat), len(self.lon))
        self.ncells = self.shape[0] * self.shape[1]
        self.x, self.y = (a.ravel() for a in np.meshgrid(self.lon, self.lat))
        self.region = np.select([self.x < 135, self.y < 30, self.y < 42], [0, 1, 2], default=3)
        self.ocean = ds.ocean.to_numpy().astype(bool).ravel()
        lat_e = np.clip(np.r_[self.lat - .125, self.lat[-1] + .125], 20, 55)
        lon_e = np.clip(np.r_[self.lon - .125, self.lon[-1] + .125], 120, 180)
        self.area = np.outer(np.diff(np.sin(np.deg2rad(lat_e))),
                             np.diff(np.deg2rad(lon_e))).ravel()


def read_split(ds, grid, name):
    low, high = SPLITS[name]
    block = ds.sel(time=slice(low, high))
    dates = pd.DatetimeIndex(block.time.to_numpy())
    fields = {k: block[k].transpose("time", "latitude", "longitude").to_numpy().reshape(len(dates), -1)
              for k in ("pisces_chla", "satellite_chla", "satellite_coverage", *DRIVERS)}
    raw, target, coverage = (fields[k] for k in ("pisces_chla", "satellite_chla", "satellite_coverage"))
    eligible = grid.ocean & np.isfinite(raw) & (raw > 0) & np.isfinite(target) & (target > 0)
    eligible &= coverage >= OBS_COVERAGE
    initial = int(eligible.sum())
    for key in DRIVERS:
        eligible &= np.isfinite(fields[key])
    t, cell = np.nonzero(eligible)
    raw, target = raw[t, cell], target[t, cell]
    month = dates.month.to_numpy()[t] - 1
    angle = month * (np.pi / 6)
    matrix = np.empty((len(t), len(FEATURES)), dtype="float32")
    matrix[:, 0] = np.log(raw + EPS)
    matrix[:, 1] = grid.x[cell]
    matrix[:, 2] = grid.y[cell]
    matrix[:, 3] = np.sin(angle)
    matrix[:, 4] = np.cos(angle)
    for j, key in enumerate(DRIVERS, start=5):
        matrix[:, j] = fields[key][t, cell]
    print(f"{name}: {len(dates)} months, {len(t):,} matched rows ({initial-len(t):,} drivers missing)", flush=True)
    return {"dates": dates, "t": t, "cell": cell, "raw": raw, "target": target, "x": matrix,
            "group": grid.region[cell], "month": month, "weight": grid.area[cell],
            "before_driver_mask": initial, "n": len(t)}


def season_fit(train):
    tags = train["group"] * 12 + train["month"]
    weight = train["weight"]
    residual = np.log(train["target"] + EPS) - train["x"][:, 0]
    sums = np.bincount(tags, weights=weight * residual, minlength=48)
    total = np.bincount(tags, weights=weight, minlength=48)
    if np.any(total <= 0):
        raise ValueError("missing training observations in a month-region stratum")
    return (sums / total).reshape(4, 12)


def sample_train(train):
    rng = np.random.default_rng(SEED)
    chosen, weights = [], []
    # The stratum population area determines its influence even if it was sampled at a different rate.
    key = train["t"] * 4 + train["group"]
    order = np.argsort(key, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    for group in groups:
        rows = rng.choice(group, size=min(len(group), SAMPLE_PER_STRATUM), replace=False)
        area = train["weight"]
        chosen.append(rows)
        weights.append(area[rows] * area[group].sum() / area[rows].sum())
    rows, weights = np.concatenate(chosen), np.concatenate(weights)
    return rows, weights / weights.mean()


def baseline_log(split, seasonal):
    return split["x"][:, 0] + seasonal[split["group"], split["month"]]


def concentration(logs):
    result = np.maximum(0, np.exp(logs) - EPS)
    if not np.all(np.isfinite(result)):
        raise ValueError("non-finite calibrated concentration")
    return result


def rmse(actual, pred, area):
    return float(np.sqrt(np.average((pred - actual) ** 2, weights=area)))


def tune(train, val, seasonal):
    rows, weights = sample_train(train)
    x = train["x"][rows]
    y = np.log(train["target"][rows] + EPS) - baseline_log(train, seasonal)[rows]
    baseline = baseline_log(val, seasonal)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    transformed = scaler.transform(x)
    val_linear = scaler.transform(val["x"])
    entries = []
    best_linear = best_tree = None
    score_linear = score_tree = float("inf")
    for alpha in (.1, 1, 10, 100):
        start = perf_counter()
        model = Ridge(alpha=alpha).fit(transformed, y, sample_weight=weights)
        score = rmse(val["target"], concentration(baseline + model.predict(val_linear)), val["weight"])
        entries.append({"model": "P2", "alpha": alpha, "rmse": score, "seconds": perf_counter() - start})
        if score < score_linear:
            score_linear, best_linear = score, model
    for rounds, leaves, l2 in product((100, 200), (15, 31), (0, 1)):
        start = perf_counter()
        params = {"max_iter": rounds, "max_leaf_nodes": leaves, "l2_regularization": l2}
        tree = HistGradientBoostingRegressor(
            **params, learning_rate=.07, min_samples_leaf=35, early_stopping=False, random_state=SEED)
        tree.fit(x, y, sample_weight=weights)
        score = rmse(val["target"], concentration(baseline + tree.predict(val["x"])), val["weight"])
        entry = {"model": "P3", **params, "rmse": score, "seconds": perf_counter() - start}
        entries.append(entry)
        print(f"P3 {params} validation RMSE {score:.6f} ({entry['seconds']:.1f} s)", flush=True)
        if score < score_tree:
            score_tree, best_tree = score, tree
    no_mld = [i for i, name in enumerate(FEATURES) if name != "mld"]
    without_mld = HistGradientBoostingRegressor(**best_tree.get_params()).fit(
        x[:, no_mld], y, sample_weight=weights)
    pd.DataFrame(entries).to_csv(RESULTS / "调参记录.csv", index=False, encoding="utf-8-sig")
    return {"seasonal": seasonal, "scaler": scaler, "linear": best_linear, "tree": best_tree,
            "without_mld": without_mld, "without_mld_columns": no_mld,
            "features": FEATURES, "n_sample": len(rows)}


def predictions(split, models):
    base = baseline_log(split, models["seasonal"])
    x = split["x"]
    return {
        "obs": split["target"],
        "P0": split["raw"],
        "P1": concentration(base),
        "P2": concentration(base + models["linear"].predict(models["scaler"].transform(x))),
        "P3": concentration(base + models["tree"].predict(x)),
        ABLATION: concentration(base + models["without_mld"].predict(x[:, models["without_mld_columns"]])),
    }


def evaluate(split, pred, stage):
    pool, months, seasonal = [], [], []
    scope = [(name, split["group"] == i) for i, name in enumerate(REGIONS)]
    scope.insert(0, ("全区", np.ones(split["n"], dtype=bool)))
    for region, mask in scope:
        w, obs = split["weight"][mask], pred["obs"][mask]
        month = split["month"][mask]
        time = split["t"][mask]
        time_area = np.bincount(time, weights=w, minlength=len(split["dates"]))
        season_area = np.bincount(month, weights=w, minlength=12)
        count = np.bincount(time, minlength=len(split["dates"]))
        for name, values in pred.items():
            value = values[mask]
            err = value - obs
            pool.append({"stage": stage, "region": region, "model": name, "n": len(value),
                         "rmse": rmse(obs, value, w), "mae": np.average(abs(err), weights=w),
                         "bias": np.average(err, weights=w)})
            level = np.bincount(month, weights=w * value, minlength=12) / season_area
            for month_num, c in enumerate(level, 1):
                seasonal.append({"stage": stage, "region": region, "model": name,
                                 "month": month_num, "chla": c})
            monthly_level = np.bincount(time, weights=w * value, minlength=len(time_area)) / time_area
            monthly_rmse = np.sqrt(np.bincount(time, weights=w * err**2, minlength=len(time_area)) / time_area)
            for date, c, score, n in zip(split["dates"], monthly_level, monthly_rmse, count):
                months.append({"stage": stage, "region": region, "model": name,
                               "month": date.strftime("%Y-%m"), "chla": c, "rmse": score, "n": int(n)})
    return pd.DataFrame(pool), pd.DataFrame(months), pd.DataFrame(seasonal)


def reference(train, outputs, grid):
    tag = train["month"] * grid.ncells + train["cell"]
    counts = np.bincount(tag, minlength=12 * grid.ncells)
    return {key: np.divide(np.bincount(tag, weights=value, minlength=len(counts)), counts,
                           out=np.full(len(counts), np.nan), where=counts >= 6)
            for key, value in outputs.items()}


def annual_anomalies(test, pred, climate, grid):
    entries = []
    tag = test["month"] * grid.ncells + test["cell"]
    scope = [(name, test["group"] == i, grid.region == i) for i, name in enumerate(REGIONS)]
    scope.insert(0, ("全区", np.ones(test["n"], dtype=bool), np.ones(grid.ncells, dtype=bool)))
    dates = test["dates"]
    for region, mask, cellmask in scope:
        keep = mask & np.isfinite(climate["obs"][tag])
        t = test["t"][keep]
        area = test["weight"][keep]
        by_month = np.bincount(t, weights=area, minlength=len(dates))
        valid_month = by_month >= .50 * grid.area[grid.ocean & cellmask].sum()
        for name, value in pred.items():
            anomaly = value[keep] - climate[name][tag[keep]]
            avg = np.divide(np.bincount(t, weights=area * anomaly, minlength=len(dates)), by_month,
                            out=np.full(len(dates), np.nan), where=valid_month)
            for year in sorted(dates.year.unique()):
                vals = avg[dates.year == year]
                n = int(np.isfinite(vals).sum())
                entries.append({"region": region, "model": name, "year": int(year),
                                "n_months": n, "anomaly": float(np.mean(vals)) if n == 12 else np.nan})
    return pd.DataFrame(entries)


def output_grid(split, pred, grid):
    layers = {}
    for k, value in pred.items():
        field = np.full((len(split["dates"]), grid.ncells), np.nan, dtype="float32")
        field[split["t"], split["cell"]] = value
        layers[k] = (("time", "latitude", "longitude"), field.reshape(len(field), *grid.shape),
                     {"units": "mg m-3"})
    ds = xr.Dataset(layers, coords={"time": split["dates"], "latitude": grid.lat, "longitude": grid.lon},
                    attrs={"scope": "2020–2025 common satellite-and-driver evaluation mask",
                           "source": "CMEMS/GlobColour and aligned environmental records",
                           "training": "2002–2014", "validation": "2015–2019"})
    path = RESULTS / "留出期配对回报.nc"
    temp = path.with_suffix(".partial.nc")
    ds.to_netcdf(temp, engine="h5netcdf",
                 encoding={k: {"zlib": True, "complevel": 3, "chunksizes": (1, *grid.shape)} for k in layers})
    temp.replace(path)


def main():
    RESULTS.mkdir(exist_ok=True)
    started = perf_counter()
    protocol = {
        "data_sha256": _hash(SOURCE), "region": [120, 180, 20, 55], "splits": SPLITS,
        "common_mask": "ocean & paired positive Chl-a & satellite area fraction >= 0.5 & all drivers finite",
        "loss": "area-weighted RMSE in mg/m3", "features": FEATURES, "epsilon": EPS, "seed": SEED,
        "fit_sampling": f"up to {SAMPLE_PER_STRATUM} rows for each month × region, reweighted to population area",
        "ridge_alpha": [.1, 1, 10, 100], "tree_grid": {"max_iter": [100, 200], "max_leaf_nodes": [15, 31],
                                                        "l2_regularization": [0, 1]},
        "tree_fixed": {"learning_rate": .07, "min_samples_leaf": 35, "early_stopping": False},
        "ablation": "remove MLD and refit using the P3-selected hyperparameters on the same training sample",
        "annual_reference": "2002–2014 grid/month climatology; 6+ paired reference years, 12 evaluation months each covering >= 50% regional ocean area",
        "sklearn": sklearn.__version__,
    }
    dump(RESULTS / "实验协议.json", protocol)
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        grid = Grid(ds)
        train = read_split(ds, grid, "train")
        val = read_split(ds, grid, "validation")
        models = tune(train, val, season_fit(train))
        val_prediction = predictions(val, models)
        val_results = evaluate(val, val_prediction, "validation")
        val_scores = val_results[0].query("region == '全区'").set_index("model").rmse.to_dict()
        winner = min(MAIN_MODELS, key=lambda name: val_scores[name])
        lock = {"validation_winner": winner, "validation_rmse": val_scores,
                "ridge_alpha": models["linear"].alpha, "tree": models["tree"].get_params(),
                "n_train_common": train["n"], "n_fit_sample": models["n_sample"], "n_validation": val["n"],
                "train_before_driver_mask": train["before_driver_mask"],
                "validation_before_driver_mask": val["before_driver_mask"]}
        dump(RESULTS / "测试前锁定配置.json", lock)
        joblib.dump(models, RESULTS / "校准模型.joblib", compress=3)
        del val, val_prediction
        climate = reference(train, predictions(train, models), grid)
        del train
        print("Training-reference climatology ready. Reading holdout observations now.", flush=True)
        test = read_split(ds, grid, "test")
    predicted = predictions(test, models)
    test_results = evaluate(test, predicted, "test")
    for name, v, t in zip(("误差汇总", "逐月评价", "季节循环"), val_results, test_results):
        pd.concat([v, t], ignore_index=True).to_csv(RESULTS / f"{name}.csv", index=False,
                                                    encoding="utf-8-sig", float_format="%.9g")
    annual_anomalies(test, predicted, climate, grid).to_csv(
        RESULTS / "测试期年际距平.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    output_grid(test, predicted, grid)
    dump(RESULTS / "运行结果.json", {"n_test": test["n"], "test_before_driver_mask": test["before_driver_mask"],
                                   "total_seconds": perf_counter() - started, **lock})
    print(test_results[0].query("region == '全区'").to_string(index=False), flush=True)


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
