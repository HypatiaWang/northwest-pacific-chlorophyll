"""Reproduce N2: a ridge correction on the frozen N1 mechanism output.

N1 ecological parameters are read from the locked N1 selection and are never
changed here.  The residual target is log(observed + EPS) - log(N1 + EPS).
Feature scaling and ridge fitting use 2002-2014 only.  Feature set and alpha
are selected on 2015-2019 and locked before 2020-2025 is opened.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xarray as xr

from run_first_trial import (
    DEFAULT_VMAX_L, OUT, PERIODS, SOURCE, STEP,
    metrics, observation, prepare_drivers, simulation,
)
from run_parameter_search import DEFAULT, PARAMETERS

ROOT = Path(__file__).resolve().parent
TAG = "N2统计修正_"
N1_SELECTION = OUT / "N1机制调参_验证期选型.json"
N1_MONTHLY = OUT / "N1机制调参_逐月模拟与过程.csv"
LOCK = OUT / f"{TAG}运行前锁定.json"
SELECTION = OUT / f"{TAG}验证期锁定.json"
LON, LAT = 144.5, 34.5
EPS = 1e-4
ALPHAS = (.1, 1.0, 10.0, 100.0, 1000.0)
FEATURE_SETS = {
    "month_n1": ("month", "log_n1"),
    "month_n1_mld_sla": ("month", "log_n1", "log_mld", "sla"),
    "month_n1_env": ("month", "log_n1", "log_mld", "sla", "sst", "log_par"),
}
CALIBRATION = slice("2002", "2014")
VALIDATION = slice("2015", "2019")
TEST = slice("2020", "2025")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def lock_protocol():
    payload = {
        "experiment": "N2",
        "site": {"id": "T1", "longitude": LON, "latitude": LAT},
        "source_sha256": sha256(SOURCE),
        "implementation_sha256": {
            "run_n2.py": sha256(Path(__file__)),
            "nemuro_box.py": sha256(ROOT / "nemuro_box.py"),
            "run_first_trial.py": sha256(ROOT / "run_first_trial.py"),
            "N1_selection": sha256(N1_SELECTION),
            "N1_monthly": sha256(N1_MONTHLY),
        },
        "periods": PERIODS,
        "epsilon_mg_m3": EPS,
        "target": "log(satellite_chla + EPS) - log(N1_chla + EPS)",
        "inverse": "max(exp(predicted_log) - EPS, 0)",
        "feature_sets": {name: list(features) for name, features in FEATURE_SETS.items()},
        "alpha_grid": list(ALPHAS),
        "selection": "Lowest 2015-2019 RMSE; ties prefer earlier feature set then smaller alpha",
        "fallback": "If the best ridge candidate does not beat N1 on validation, final N2 equals N1",
        "test_policy": "2020-2025 satellite observations are opened only after the validation lock exists",
    }
    payload = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    if LOCK.exists():
        if json.loads(LOCK.read_text(encoding="utf-8")) != payload:
            raise ValueError("N2 inputs or implementation differ from the existing pre-run lock")
    else:
        write_json(LOCK, payload)
    return payload


def read_block(first, last, with_observation):
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        variables = ["sst", "mld", "sla", "par"]
        if with_observation:
            variables += ["satellite_chla", "satellite_coverage"]
        block = point[variables].sel(time=slice(first, last)).load()
    frame = pd.DataFrame(index=pd.DatetimeIndex(block.time.values))
    for name in variables:
        frame[name] = block[name].values
    if with_observation:
        observed = block.satellite_chla.where(
            (block.satellite_coverage >= .5) & (block.satellite_chla > 0))
        frame["satellite_chla"] = observed.values
    else:
        frame["satellite_chla"] = np.nan
    return frame


def design_matrix(frame, feature_set):
    missing = frame[["log_n1", "log_mld", "sla", "sst", "log_par"]].isna().any().any()
    if missing:
        raise ValueError("N2 features contain missing values")
    columns = {}
    for month in range(1, 13):
        columns[f"month_{month:02d}"] = (frame.index.month == month).astype(float)
    columns["log_n1"] = frame.log_n1.to_numpy()
    columns["log_mld"] = frame.log_mld.to_numpy()
    columns["sla"] = frame.sla.to_numpy()
    columns["sst"] = frame.sst.to_numpy()
    columns["log_par"] = frame.log_par.to_numpy()
    names = list(FEATURE_SETS[feature_set])
    expanded = []
    for name in names:
        if name == "month":
            expanded.extend(f"month_{month:02d}" for month in range(1, 13))
        else:
            expanded.append(name)
    return pd.DataFrame(columns, index=frame.index)[expanded]


def concentration(predicted_log):
    values = np.maximum(np.exp(predicted_log) - EPS, 0.0)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite N2 concentration")
    return values


def fit_candidate(train, feature_set, alpha):
    x = design_matrix(train, feature_set)
    y = np.log(train.satellite_chla + EPS) - train.log_n1
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=alpha, fit_intercept=True).fit(scaler.transform(x), y)
    return scaler, model


def predict_candidate(frame, feature_set, scaler, model):
    x = design_matrix(frame, feature_set)
    return concentration(frame.log_n1.to_numpy() + model.predict(scaler.transform(x)))


def select_candidate(pre):
    train = pre.loc[CALIBRATION].dropna(subset=["satellite_chla"])
    validation = pre.loc[VALIDATION].dropna(subset=["satellite_chla"])
    if len(train) < 120 or len(validation) < 48:
        raise ValueError("Insufficient matched N2 observations")
    rows = []
    for feature_set in FEATURE_SETS:
        for alpha in ALPHAS:
            scaler, model = fit_candidate(train, feature_set, alpha)
            prediction = predict_candidate(validation, feature_set, scaler, model)
            score = metrics(pd.Series(prediction, index=validation.index), validation.satellite_chla)
            rows.append({
                "feature_set": feature_set,
                "alpha": alpha,
                "n_features": len(FEATURE_SETS[feature_set]) + 11,
                "validation_rmse": score["rmse"],
                "validation_mae": score["mae"],
                "validation_bias": score["bias"],
                "validation_peak": score["model_peak_month"],
                "satellite_peak": score["satellite_peak_month"],
                "validation_amplitude": score["model_seasonal_amplitude"],
            })
    table = pd.DataFrame(rows)
    table["feature_order"] = table.feature_set.map({name: i for i, name in enumerate(FEATURE_SETS)})
    best = table.sort_values(["validation_rmse", "feature_order", "alpha"]).iloc[0]
    return table, best, train, validation


def lock_validation(table, best, train, validation, n1_validation_rmse):
    feature_set = str(best.feature_set)
    alpha = float(best.alpha)
    use_ridge = bool(best.validation_rmse < n1_validation_rmse)
    payload = {
        "selection_rule": "Lowest 2015-2019 RMSE; ties prefer earlier feature set then smaller alpha",
        "n1_validation_rmse": float(n1_validation_rmse),
        "best_ridge_validation_rmse": float(best.validation_rmse),
        "selected_feature_set": feature_set,
        "selected_alpha": alpha,
        "selected_features": list(FEATURE_SETS[feature_set]),
        "use_ridge": use_ridge,
        "final_n2": "ridge" if use_ridge else "N1_fallback",
        "selection_csv_sha256": sha256(OUT / f"{TAG}验证选型.csv"),
        "train_months": len(train),
        "validation_months": len(validation),
        "test_years": [2020, 2025],
    }
    if SELECTION.exists():
        if json.loads(SELECTION.read_text(encoding="utf-8")) != payload:
            raise ValueError("N2 validation selection differs from the existing lock")
    else:
        write_json(SELECTION, payload)
    return payload


def set_font():
    path = Path("C:/Windows/Fonts/msyh.ttc")
    if path.exists():
        fontManager.addfont(path)
        plt.rcParams["font.family"] = FontProperties(fname=path).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def style_axis(ax):
    ax.grid(axis="y", color="#dce5e5", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)


def figures(result, selection):
    set_font()
    holdout = result.loc["2020":"2025"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 6.5), sharex=False)
    top.plot(holdout.satellite_chla, color="#253c4b", linewidth=1.8, label="卫星观测")
    top.plot(holdout.N0, color="#b87938", linestyle="--", linewidth=1.5, label="N0 默认机制")
    top.plot(holdout.N1, color="#7f77dd", linestyle="-.", linewidth=1.6, label="N1 机制调参")
    top.plot(holdout.N2, color="#16756e", linewidth=1.8, label="N2 岭回归修正")
    top.set_ylabel("叶绿素 a (mg/m³)")
    top.set_title("N2 留出期逐月对照", loc="left")
    top.legend(frameon=False, ncol=4, fontsize=8.2)
    style_axis(top)

    monthly = holdout.groupby(lambda value: value.month).mean(numeric_only=True)
    bottom.plot(monthly.index, monthly.satellite_chla, color="#253c4b", marker="o", linewidth=1.8, label="卫星观测")
    bottom.plot(monthly.index, monthly.N0, color="#b87938", marker="o", linestyle="--", linewidth=1.5, label="N0 默认机制")
    bottom.plot(monthly.index, monthly.N1, color="#7f77dd", marker="o", linestyle="-.", linewidth=1.6, label="N1 机制调参")
    bottom.plot(monthly.index, monthly.N2, color="#16756e", marker="o", linewidth=1.8, label="N2 岭回归修正")
    bottom.set_ylabel("留出期月均叶绿素 a (mg/m³)")
    bottom.set_xlabel("月份")
    bottom.set_xticks(range(1, 13))
    bottom.set_title("N2 留出期季节循环", loc="left")
    bottom.legend(frameon=False, ncol=4, fontsize=8.2)
    style_axis(bottom)
    fig.suptitle("T1：144.5°E、34.5°N", x=.08, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUT / f"{TAG}留出期对照.png", dpi=200)
    plt.close(fig)

    residuals = result[["N1", "N2"]].sub(result.satellite_chla, axis=0).loc["2020":"2025"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.plot(residuals.index, residuals.N1, color="#7f77dd", linewidth=1.4, label="N1 − 卫星")
    ax.plot(residuals.index, residuals.N2, color="#16756e", linewidth=1.6, label="N2 − 卫星")
    ax.axhline(0, color="#253c4b", linewidth=1)
    ax.set_ylabel("残差 (mg/m³)")
    ax.set_title("N2 留出期残差", loc="left", fontsize=13)
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"{TAG}留出期残差.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-lock", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    protocol = lock_protocol()
    if args.check_lock:
        print("N2 pre-run lock is valid.", flush=True)
        return

    n1_selection = json.loads(N1_SELECTION.read_text(encoding="utf-8"))
    n1_params = n1_selection["selected_parameters"]
    if n1_selection["selected_method"] != "bayes":
        raise ValueError("This reproduction expects the locked N1 bayes finalist")

    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        forcing, values = prepare_drivers(point, LAT)
        dates = pd.DatetimeIndex(forcing.index)
    n0_frame, n0_checks = simulation(values, dates, DEFAULT_VMAX_L,
                                     ecology=tuple(map(float, DEFAULT[1:])))
    n1_frame, n1_checks = simulation(
        values, dates, n1_params["vmax_large"],
        ecology=tuple(n1_params[name] for name in PARAMETERS[1:]))

    old_n1 = pd.read_csv(N1_MONTHLY, parse_dates=["month"]).set_index("month")
    n1_reproduction_error = float(abs(n1_frame.chlorophyll.reindex(old_n1.index) - old_n1.N1).max())
    if n1_reproduction_error >= 1e-7:
        raise ValueError(f"Frozen N1 trajectory failed to reproduce: {n1_reproduction_error}")

    pre = read_block("2002", "2019", True)
    pre["N0"] = n0_frame.chlorophyll.reindex(pre.index)
    pre["N1"] = n1_frame.chlorophyll.reindex(pre.index)
    pre["log_n1"] = np.log(pre.N1 + EPS)
    pre["log_mld"] = np.log1p(pre.mld)
    pre["log_par"] = np.log1p(pre.par)
    if not np.isfinite(pre[["N0", "N1", "log_n1", "log_mld", "sla", "sst", "log_par"]]).all().all():
        raise ValueError("Non-finite N2 pre-test mechanism or feature values")

    table, best, train, validation = select_candidate(pre)
    table.to_csv(OUT / f"{TAG}验证选型.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    n1_validation_rmse = metrics(pre.N1.loc[VALIDATION], pre.satellite_chla.loc[VALIDATION])["rmse"]
    selection = lock_validation(table, best, train, validation, n1_validation_rmse)
    print("Locked N2 selection: " + json.dumps(selection, ensure_ascii=False), flush=True)

    # Test observations are first opened here, after the validation lock exists.
    test = read_block("2020", "2025", True)
    full = pd.concat([pre.drop(columns=["satellite_chla"]), test])
    full["N0"] = n0_frame.chlorophyll.reindex(full.index)
    full["N1"] = n1_frame.chlorophyll.reindex(full.index)
    full["log_n1"] = np.log(full.N1 + EPS)
    full["log_mld"] = np.log1p(full.mld)
    full["log_par"] = np.log1p(full.par)
    full["satellite_chla"] = pd.concat([pre.satellite_chla, test.satellite_chla])

    feature_set = selection["selected_feature_set"]
    alpha = selection["selected_alpha"]
    scaler, model = fit_candidate(full.loc[CALIBRATION].dropna(subset=["satellite_chla"]), feature_set, alpha)
    full["ridge_candidate"] = predict_candidate(full, feature_set, scaler, model)
    full["N2"] = full.ridge_candidate if selection["use_ridge"] else full.N1

    rows = []
    for name in ("N0", "N1", "ridge_candidate", "N2"):
        for stage, (first, last) in PERIODS.items():
            rows.append({"experiment": name, "period": stage,
                         **metrics(full[name].loc[first:last], full.satellite_chla.loc[first:last])})
    scores = pd.DataFrame(rows)
    n0_rmse = scores[scores.experiment == "N0"].set_index("period").rmse
    n1_rmse = scores[scores.experiment == "N1"].set_index("period").rmse
    scores["rmse_ratio_to_n0"] = scores.rmse / scores.period.map(n0_rmse)
    scores["rmse_ratio_to_n1"] = scores.rmse / scores.period.map(n1_rmse)
    scores.to_csv(OUT / f"{TAG}分时段指标.csv", index=False, encoding="utf-8-sig", float_format="%.9g")

    x = design_matrix(full.loc[CALIBRATION].dropna(subset=["satellite_chla"]), feature_set)
    coefficients = pd.DataFrame({
        "feature": x.columns,
        "coef_standardized": model.coef_,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    })
    coefficients.to_csv(OUT / f"{TAG}回归系数.csv", index=False, encoding="utf-8-sig", float_format="%.9g")

    output = full[["satellite_chla", "N0", "N1", "ridge_candidate", "N2", "sst", "mld", "sla", "par"]].copy()
    output["N1_residual"] = output.N1 - output.satellite_chla
    output["N2_residual"] = output.N2 - output.satellite_chla
    output.index.name = "month"
    output.to_csv(OUT / f"{TAG}逐月.csv", encoding="utf-8-sig", float_format="%.9g")
    figures(output, selection)

    n1_test = scores[(scores.experiment == "N1") & (scores.period == "test")].iloc[0]
    n2_test = scores[(scores.experiment == "N2") & (scores.period == "test")].iloc[0]
    report = {
        "protocol": protocol,
        "selection": selection,
        "n1_reproduction_max_abs_change": n1_reproduction_error,
        "checks": {"N0": n0_checks, "N1": n1_checks},
        "test_metrics": {
            "N0": scores[(scores.experiment == "N0") & (scores.period == "test")].iloc[0].to_dict(),
            "N1": n1_test.to_dict(),
            "N2": n2_test.to_dict(),
        },
        "interpretation": {
            "n2_beats_n1_on_test": bool(n2_test.rmse < n1_test.rmse),
            "rmse_change_percent": float((n2_test.rmse / n1_test.rmse - 1) * 100),
            "mae_change_percent": float((n2_test.mae / n1_test.mae - 1) * 100),
            "peak_month_error_change": int(n2_test.model_peak_month - n2_test.satellite_peak_month)
                                       - int(n1_test.model_peak_month - n1_test.satellite_peak_month),
            "amplitude_error_change": float(abs(n2_test.model_seasonal_amplitude - n2_test.satellite_seasonal_amplitude)
                                            - abs(n1_test.model_seasonal_amplitude - n1_test.satellite_seasonal_amplitude)),
        },
        "seconds": perf_counter() - started,
    }
    write_json(OUT / f"{TAG}结论.json", report)
    print("\n" + scores.round(5).to_string(index=False), flush=True)
    print(f"\nFrozen N1 reproduction max change: {n1_reproduction_error:.3g}", flush=True)
    print(f"Elapsed: {report['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
