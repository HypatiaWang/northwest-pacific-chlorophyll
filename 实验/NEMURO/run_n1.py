"""Reproduce the N1 mechanism-calibration experiment at the N0 site.

N1 is an experiment label, not a station label.  The station is T1
(144.5 E, 34.5 N), exactly as in the N0 baseline.  Single-parameter
screening and all search objectives use 2002-2014 only.  Finalists are
selected on 2015-2019 and locked before 2020-2025 is opened.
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
import xarray as xr

from run_first_trial import (
    DEFAULT_VMAX_L, OUT, PERIODS, SOURCE, STEP,
    metrics, observation, prepare_drivers, simulation,
)
from run_parameter_search import (
    BUDGET, DEFAULT, PARAMETERS, SEEDS, SHARED, SPAN, gp_candidate,
)

ROOT = Path(__file__).resolve().parent
SITE_ID = "T1"
LON, LAT = 144.5, 34.5
TAG = "N1机制调参_"
LOCK = OUT / f"{TAG}运行前锁定.json"
SELECTION = OUT / f"{TAG}验证期选型.json"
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


def lock_protocol(source_sha):
    payload = {
        "experiment": "N1",
        "site": {"id": SITE_ID, "longitude": LON, "latitude": LAT},
        "source_sha256": source_sha,
        "implementation_sha256": {
            "run_n1.py": sha256(Path(__file__)),
            "nemuro_box.py": sha256(ROOT / "nemuro_box.py"),
            "run_first_trial.py": sha256(ROOT / "run_first_trial.py"),
            "run_parameter_search.py": sha256(ROOT / "run_parameter_search.py"),
        },
        "periods": PERIODS,
        "parameters": list(PARAMETERS),
        "default_parameters": dict(zip(PARAMETERS, map(float, DEFAULT))),
        "screening": "one-at-a-time +/-25% on 2002-2014 RMSE",
        "search": {
            "methods": ["random", "bayes"],
            "evaluations_per_method_per_seed": BUDGET,
            "shared_initial_evaluations": SHARED,
            "seeds": list(SEEDS),
            "objective": "2002-2014 RMSE divided by the N0 calibration RMSE",
        },
        "selection": "Lowest 2015-2019 RMSE; ties prefer N0, then random, then bayes",
        "test_policy": "2020-2025 satellite observations are not opened until selection is locked",
        "step_days": STEP,
    }
    # Normalize tuples to JSON arrays so a re-read lock compares exactly.
    payload = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    if LOCK.exists():
        if json.loads(LOCK.read_text(encoding="utf-8")) != payload:
            raise ValueError("N1 inputs or implementation differ from the existing pre-run lock")
    else:
        write_json(LOCK, payload)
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


def run_search(cal_values, cal_dates, cal_obs, baseline_calibration_rmse):
    sensitivity_rows = []
    trace_rows = []
    candidate_rows = []

    def calibration_score(params):
        frame, _ = simulation(cal_values, cal_dates, float(params[0]), ecology=tuple(map(float, params[1:])))
        return metrics(frame.chlorophyll.loc[CALIBRATION], cal_obs.loc[CALIBRATION])["rmse"]

    for index, name in enumerate(PARAMETERS):
        for scale in (1 - SPAN, 1 + SPAN):
            params = DEFAULT.copy()
            params[index] *= scale
            score = calibration_score(params)
            sensitivity_rows.append({
                "parameter": name,
                "relative_input": scale,
                "value": float(params[index]),
                "calibration_rmse": score,
                "ratio_to_n0": score / baseline_calibration_rmse,
                "relative_rmse_change": score / baseline_calibration_rmse - 1,
            })

    screening = pd.DataFrame(sensitivity_rows)
    screening["abs_change"] = screening.relative_rmse_change.abs()
    ranking = screening.groupby("parameter").abs_change.mean().sort_values(ascending=False)
    selected_names = tuple(ranking.index[:3])
    selected_indices = [PARAMETERS.index(name) for name in selected_names]
    print("Sensitivity ranking: " + json.dumps(ranking.to_dict(), ensure_ascii=False), flush=True)

    for seed in SEEDS:
        initial = np.random.default_rng(seed).random((SHARED, len(selected_names)))
        for method in ("random", "bayes"):
            rng = np.random.default_rng(seed + 1000)
            points, losses = [], []
            for iteration in range(BUDGET):
                if iteration < SHARED:
                    proposal = initial[iteration]
                elif method == "random":
                    proposal = rng.random(len(selected_names))
                else:
                    proposal = gp_candidate(points, losses, rng.random((512, len(selected_names))))
                params = DEFAULT.copy()
                params[selected_indices] *= 1 - SPAN + 2 * SPAN * proposal
                score = calibration_score(params)
                loss = score / baseline_calibration_rmse
                points.append(proposal)
                losses.append(loss)
                trace_rows.append({
                    "method": method,
                    "seed": seed,
                    "iteration": iteration + 1,
                    "loss": float(loss),
                    "best_loss": float(min(losses)),
                    **dict(zip(PARAMETERS, map(float, params))),
                })
            best_index = int(np.argmin(losses))
            candidate_rows.append({
                "method": method,
                "seed": seed,
                "calibration_rmse": float(losses[best_index] * baseline_calibration_rmse),
                "calibration_ratio": float(losses[best_index]),
                **{name: float(trace_rows[-BUDGET + best_index][name]) for name in PARAMETERS},
            })
            print(f"{method} seed={seed}: best calibration ratio={min(losses):.4f}", flush=True)

    return screening, ranking, selected_names, pd.DataFrame(trace_rows), pd.DataFrame(candidate_rows)


def evaluate_finalists(candidates, pre_values, pre_dates, pre_obs, baseline_validation_rmse):
    rows = []
    frames = {}
    checks = {}
    for row in candidates.itertuples(index=False):
        params = np.array([getattr(row, name) for name in PARAMETERS], dtype=float)
        frame, check = simulation(pre_values, pre_dates, float(params[0]), ecology=tuple(map(float, params[1:])))
        score = metrics(frame.chlorophyll.loc[VALIDATION], pre_obs.loc[VALIDATION])
        rows.append({
            "method": row.method,
            "seed": row.seed,
            "validation_rmse": score["rmse"],
            "validation_ratio_to_n0": score["rmse"] / baseline_validation_rmse,
            "validation_peak": score["model_peak_month"],
            "satellite_peak": score["satellite_peak_month"],
            "validation_bias": score["bias"],
            "validation_mae": score["mae"],
            **dict(zip(PARAMETERS, map(float, params))),
        })
        frames[(row.method, int(row.seed))] = frame
        checks[(row.method, int(row.seed))] = check
    return pd.DataFrame(rows), frames, checks


def lock_selection(validation, baseline_validation_rmse):
    chosen = {}
    for method in ("random", "bayes"):
        block = validation[validation.method == method]
        row = block.sort_values(["validation_rmse", "seed"]).iloc[0]
        chosen[method] = {
            "seed": int(row.seed),
            "validation_rmse": float(row.validation_rmse),
            "parameters": {name: float(row[name]) for name in PARAMETERS},
        }
    method_order = {"random": 0, "bayes": 1}
    eligible = validation.assign(method_order=validation.method.map(method_order)).sort_values(
        ["validation_rmse", "method_order"]).iloc[0]
    if baseline_validation_rmse <= eligible.validation_rmse:
        selected_method = "N0"
        selected_params = dict(zip(PARAMETERS, map(float, DEFAULT)))
        selected_validation_rmse = float(baseline_validation_rmse)
    else:
        selected_method = str(eligible.method)
        selected_params = {name: float(eligible[name]) for name in PARAMETERS}
        selected_validation_rmse = float(eligible.validation_rmse)
    payload = {
        "selection_rule": "Lowest 2015-2019 RMSE; ties prefer N0, then random, then bayes",
        "baseline_n0_validation_rmse": float(baseline_validation_rmse),
        "method_finalists": chosen,
        "selected_method": selected_method,
        "selected_parameters": selected_params,
        "selected_validation_rmse": selected_validation_rmse,
        "test_years": [2020, 2025],
    }
    if SELECTION.exists():
        if json.loads(SELECTION.read_text(encoding="utf-8")) != payload:
            raise ValueError("N1 validation selection differs from the existing locked result")
    else:
        write_json(SELECTION, payload)
    return payload


def figures(screening, trace, result, selection):
    set_font()
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    x = np.arange(len(PARAMETERS))
    for scale, color, marker, label in ((.75, "#b87938", "o", "-25%"), (1.25, "#16756e", "s", "+25%")):
        values = [screening[(screening.parameter == name) & (screening.relative_input == scale)].ratio_to_n0.iloc[0]
                  for name in PARAMETERS]
        ax.plot(x, values, color=color, marker=marker, linewidth=1.8, label=label)
    ax.axhline(1, color="#7f77dd", linestyle="--", linewidth=1.2, label="N0")
    ax.set_xticks(x, PARAMETERS)
    ax.set_ylabel("率定期 RMSE / N0")
    ax.set_title("N1 单参数敏感性", loc="left", fontsize=13)
    ax.legend(frameon=False, ncol=3)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"{TAG}单参数敏感性.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    colors = {"random": "#b87938", "bayes": "#16756e"}
    for (method, seed), block in trace.groupby(["method", "seed"]):
        ax.plot(block.iteration, block.best_loss, color=colors[method], linewidth=1.4,
                alpha=.85, label=f"{method} / seed {seed}")
    ax.set_xlabel("真实 NEMURO 模拟次数")
    ax.set_ylabel("当前最优率定期 RMSE / N0")
    ax.set_title("N1 同预算搜索收敛", loc="left", fontsize=13)
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"{TAG}搜索收敛.png", dpi=200)
    plt.close(fig)

    holdout = result.loc["2020":"2025"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 6.5), sharex=False)
    top.plot(holdout.satellite_chla, color="#253c4b", linewidth=1.8, label="卫星观测")
    top.plot(holdout.N0, color="#b87938", linestyle="--", linewidth=1.6, label="N0 默认参数")
    top.plot(holdout.N1, color="#16756e", linewidth=1.8, label=f"N1 入选：{selection['selected_method']}")
    top.set_ylabel("叶绿素 a (mg/m³)")
    top.set_title("N1 留出期逐月对照", loc="left")
    top.legend(frameon=False, ncol=3, fontsize=8.5)
    style_axis(top)
    monthly = result.loc["2020":"2025"].groupby(lambda value: value.month).mean(numeric_only=True)
    bottom.plot(monthly.index, monthly.satellite_chla, color="#253c4b", marker="o", linewidth=1.8, label="卫星观测")
    bottom.plot(monthly.index, monthly.N0, color="#b87938", marker="o", linestyle="--", linewidth=1.6, label="N0 默认参数")
    bottom.plot(monthly.index, monthly.N1, color="#16756e", marker="o", linewidth=1.8, label="N1 入选")
    bottom.set_ylabel("留出期月均叶绿素 a (mg/m³)")
    bottom.set_xlabel("月份")
    bottom.set_xticks(range(1, 13))
    bottom.set_title("N1 留出期季节循环", loc="left")
    bottom.legend(frameon=False, ncol=3, fontsize=8.5)
    style_axis(bottom)
    fig.suptitle("T1：144.5°E、34.5°N", x=.08, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUT / f"{TAG}留出期对照.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-lock", action="store_true", help="Validate the pre-run lock without running simulations")
    args = parser.parse_args()
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    protocol = lock_protocol(sha256(SOURCE))
    if args.check_lock:
        print("N1 pre-run lock is valid.", flush=True)
        return

    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        forcing, values = prepare_drivers(point, LAT)
        dates = pd.DatetimeIndex(forcing.index)
        pre_mask = dates.year <= 2019
        pre_values, pre_dates = values[pre_mask], dates[pre_mask]
        cal_mask = dates.year <= 2014
        cal_values, cal_dates = values[cal_mask], dates[cal_mask]
        pre_obs = observation(point, "2002", "2019")

    baseline_cal_frame, _ = simulation(cal_values, cal_dates, DEFAULT_VMAX_L,
                                       ecology=tuple(map(float, DEFAULT[1:])))
    baseline_calibration_rmse = metrics(baseline_cal_frame.chlorophyll.loc[CALIBRATION],
                                         pre_obs.loc[CALIBRATION])["rmse"]
    baseline_pre_frame, baseline_pre_checks = simulation(
        pre_values, pre_dates, DEFAULT_VMAX_L, ecology=tuple(map(float, DEFAULT[1:])))
    baseline_validation_rmse = metrics(baseline_pre_frame.chlorophyll.loc[VALIDATION],
                                        pre_obs.loc[VALIDATION])["rmse"]

    screening, ranking, selected_names, trace, candidates = run_search(
        cal_values, cal_dates, pre_obs, baseline_calibration_rmse)
    screening.to_csv(OUT / f"{TAG}单参数敏感性.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    trace.to_csv(OUT / f"{TAG}搜索轨迹.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    candidates.to_csv(OUT / f"{TAG}候选率定结果.csv", index=False, encoding="utf-8-sig", float_format="%.9g")

    validation, pre_frames, pre_checks = evaluate_finalists(
        candidates, pre_values, pre_dates, pre_obs, baseline_validation_rmse)
    validation.to_csv(OUT / f"{TAG}候选验证评价.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    selection = lock_selection(validation, baseline_validation_rmse)
    print("Locked N1 selection: " + json.dumps(selection, ensure_ascii=False), flush=True)

    # The test observations are first opened here, after the selection lock exists.
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        test_obs = observation(point, "2020", "2025")
    full_obs = pd.concat([pre_obs, test_obs])

    baseline_full_frame, baseline_full_checks = simulation(
        values, dates, DEFAULT_VMAX_L, ecology=tuple(map(float, DEFAULT[1:])))
    predictions = {"N0": baseline_full_frame.chlorophyll}
    checks_all = {"N0": baseline_full_checks}
    for method in ("random", "bayes"):
        finalist = selection["method_finalists"][method]
        finalist_params = finalist["parameters"]
        finalist_frame, finalist_checks = simulation(
            values, dates, finalist_params["vmax_large"],
            ecology=tuple(finalist_params[name] for name in PARAMETERS[1:]))
        predictions[method] = finalist_frame.chlorophyll
        checks_all[method] = finalist_checks
    selected_method = selection["selected_method"]
    selected_params = selection["selected_parameters"]
    if selected_method == "N0":
        selected_frame, selected_checks = baseline_full_frame, baseline_full_checks
    else:
        selected_frame, selected_checks = simulation(
            values, dates, selected_params["vmax_large"],
            ecology=tuple(selected_params[name] for name in PARAMETERS[1:]))
    predictions["N1"] = selected_frame.chlorophyll
    checks_all["N1"] = selected_checks
    if selected_method != "N0":
        selected_seed = selection["method_finalists"][selected_method]["seed"]
        source_frame = pre_frames[(selected_method, selected_seed)].chlorophyll.reindex(dates)
        # Causal integration must give identical pre-test values whether run alone or through 2025.
        difference = float(abs(source_frame.loc[:"2019"] - selected_frame.chlorophyll.loc[:"2019"]).max())
        if difference >= 1e-7:
            raise ValueError(f"Selected pre-test trajectory failed to reproduce: {difference}")

    halfstep, _ = simulation(values, dates, selected_params["vmax_large"], step=STEP / 2,
                             ecology=tuple(selected_params[name] for name in PARAMETERS[1:]))
    step_change = float(abs(selected_frame.chlorophyll - halfstep.chlorophyll).max())
    if step_change >= .01:
        raise ValueError(f"N1 monthly Chl-a is sensitive to step halving: {step_change}")

    rows = []
    for name, prediction in predictions.items():
        for stage, (first, last) in PERIODS.items():
            rows.append({"experiment": name, "period": stage,
                         **metrics(prediction.loc[first:last], full_obs.loc[first:last])})
    scores = pd.DataFrame(rows)
    scores["rmse_ratio_to_n0"] = scores.rmse / scores[scores.experiment == "N0"].set_index("period").rmse.reindex(scores.period).to_numpy()
    scores.to_csv(OUT / f"{TAG}分时段指标.csv", index=False, encoding="utf-8-sig", float_format="%.9g")

    result = pd.DataFrame(index=dates)
    result["satellite_chla"] = full_obs
    for name in ("N0", "random", "bayes", "N1"):
        result[name] = predictions[name]
    for field in ("PS", "PL", "NO3", "Si", "gpp_ps", "gpp_pl", "light_limitation",
                  "nutrient_lim_ps", "nutrient_lim_pl", "net_n_exchange_export"):
        result[f"N1_{field}"] = selected_frame[field]
    result.index.name = "month"
    result.to_csv(OUT / f"{TAG}逐月模拟与过程.csv", encoding="utf-8-sig", float_format="%.9g")

    figures(screening, trace, result, selection)
    n0_test = scores[(scores.experiment == "N0") & (scores.period == "test")].iloc[0]
    n1_test = scores[(scores.experiment == "N1") & (scores.period == "test")].iloc[0]
    report = {
        "protocol": protocol,
        "sensitivity_ranking": ranking.to_dict(),
        "screened_parameters": list(selected_names),
        "selection": selection,
        "test_metrics": {"N0": n0_test.to_dict(), "N1": n1_test.to_dict()},
        "checks": checks_all,
        "selected_max_step_halving_chl_change": step_change,
        "interpretation": {
            "test_improvement": bool(n1_test.rmse < n0_test.rmse),
            "peak_month_error_change": int(n1_test.model_peak_month - n1_test.satellite_peak_month)
                                       - int(n0_test.model_peak_month - n0_test.satellite_peak_month),
            "amplitude_error_change": float(abs(n1_test.model_seasonal_amplitude - n1_test.satellite_seasonal_amplitude)
                                            - abs(n0_test.model_seasonal_amplitude - n0_test.satellite_seasonal_amplitude)),
        },
        "seconds": perf_counter() - started,
    }
    write_json(OUT / f"{TAG}结论.json", report)
    print("\n" + scores.round(5).to_string(index=False), flush=True)
    print(f"\nStep-halving maximum monthly Chl-a change: {step_change:.6g} mg/m3", flush=True)
    print(f"Elapsed: {report['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
