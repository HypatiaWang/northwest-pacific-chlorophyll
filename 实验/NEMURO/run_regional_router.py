"""First regional NEMURO router: classify environment, then select a fixed recipe.

Classification uses calibration-period (2002-2014) longitude, surface nitrate and
winter mixed-layer depth only. Satellite chlorophyll and all errors are forbidden
inputs. Recipes are pre-registered before scoring and are never tuned per site.
The router is a safeguard, not a solution to subtropical population extinction:
that region falls back to N0 and is explicitly flagged for process diagnosis.
"""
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

from nemuro_box import DEFAULT_ECOLOGY, DEFAULT_VMAX_L, DIAG_NAMES, STATE_NAMES, integrate
from run_first_trial import OUT, PERIODS, SOURCE, STEP, metrics, observation, prepare_drivers

ROOT = Path(__file__).resolve().parent
TAG = "分区路由_"
LOCK = OUT / "分区路由_运行前锁定.json"
SITES = [
    {"id": "T1", "lon": 144.5, "lat": 34.5},
    {"id": "W3", "lon": 132.5, "lat": 38.5},
    {"id": "S3", "lon": 167.5, "lat": 27.5},
    {"id": "T3", "lon": 171.5, "lat": 35.5},
    {"id": "N3", "lon": 175.5, "lat": 49.5},
    {"id": "W5", "lon": 130.5, "lat": 35.5},
    {"id": "S4", "lon": 158.5, "lat": 29.5},
    {"id": "T4", "lon": 164.5, "lat": 39.5},
    {"id": "N4", "lon": 168.5, "lat": 45.5},
]
# Order matters: nutrient-poor subtropical water is diagnosed before the north.
RULES = [
    {"name": "副热带贫营养", "test": "winter_no3 < 0.1 mmol/m3",
     "recipe": {"exchange_days": 60., "c_chl": 50., "kd_scale": 1.},
     "action": "N0 safeguard; population extinction requires process diagnosis"},
    {"name": "北部富营养", "test": "winter_no3 >= 5 mmol/m3",
     "recipe": {"exchange_days": 180., "c_chl": 100., "kd_scale": .4},
     "action": "locked structural candidate"},
    {"name": "西缘带", "test": "longitude < 137 E",
     "recipe": {"exchange_days": 60., "c_chl": 50., "kd_scale": 1.},
     "action": "N0 safeguard; horizontal transport and local optics unresolved"},
    {"name": "中纬外海", "test": "otherwise",
     "recipe": {"exchange_days": 180., "c_chl": 100., "kd_scale": .4},
     "action": "locked structural candidate"},
]
PROTOCOL = {
    "purpose": "Implement regional parameterization without satellite-based classification or per-site tuning",
    "sites": SITES,
    "classification_period": ["2002", "2014"],
    "classification_features": ["longitude", "winter_mean_surface_no3"],
    "forbidden_classification_inputs": ["satellite_chla", "RMSE", "validation/test scores"],
    "rules_in_order": RULES,
    "boundary_policy": "Each site uses its own 2002-2014 PISCES surface nutrient climatology",
    "selection": "None in this run; recipes are pre-registered safeguards and locked candidate",
}


def classify(features):
    """Return an auditable region and recipe from environmental features only."""
    no3 = float(features["winter_no3"])
    lon = float(features["longitude"])
    if not np.isfinite(no3) or not np.isfinite(lon):
        raise ValueError("Non-finite classification feature")
    if no3 < .1:
        key = "subtropical"
    elif no3 >= 5.:
        key = "north"
    elif lon < 137.:
        key = "west"
    else:
        key = "temperate"
    return key, RULES[["subtropical", "north", "west", "temperate"].index(key)]


def features_for(point):
    block = point[["no3", "mld"]].sel(time=slice("2002", "2014")).load()
    winter = block.where(block.time.dt.month.isin([12, 1, 2]))
    return {"longitude": float(point.longitude), "latitude": float(point.latitude),
            "winter_no3": float(winter.no3.mean()),
            "winter_mld": float(winter.mld.mean()),
            "mean_no3": float(block.no3.mean())}


def integrate_recipe(drivers, dates, recipe, step=STEP):
    states, diags, checks = integrate(
        drivers, DEFAULT_VMAX_L, recipe["exchange_days"], step, False,
        DEFAULT_ECOLOGY, kd_scale=recipe["kd_scale"])
    if not np.isfinite(states).all() or checks[0] < -1e-8 or checks[1] > 1e-8:
        raise ValueError(f"Invalid integration: {checks}")
    frame = pd.DataFrame(np.hstack([states, diags]), index=dates, columns=STATE_NAMES + DIAG_NAMES)
    pred = (133. / 17.) * 12. / recipe["c_chl"] * (frame.PS + frame.PL)
    diagnostic = dict(zip(("min_state", "max_monthly_budget_residual", "spinup_cycles", "spinup_state_change"),
                          (float(v) for v in checks)))
    diagnostic["mean_phytoplankton_n"] = float((frame.PS + frame.PL).mean())
    diagnostic["max_phytoplankton_n"] = float((frame.PS + frame.PL).max())
    return pred, frame, diagnostic


def verify_rules():
    cases = [
        ({"longitude": 160., "winter_no3": .01}, "subtropical"),
        ({"longitude": 175., "winter_no3": 18.}, "north"),
        ({"longitude": 132., "winter_no3": 1.}, "west"),
        ({"longitude": 144., "winter_no3": 1.}, "temperate"),
    ]
    for features, expected in cases:
        assert classify(features)[0] == expected
    for recipe in (RULES[0]["recipe"], RULES[1]["recipe"], RULES[2]["recipe"], RULES[3]["recipe"]):
        assert recipe["exchange_days"] > 0 and recipe["c_chl"] > 0 and recipe["kd_scale"] > 0


def lock_protocol(sha):
    payload = {**PROTOCOL, "source_sha256": sha}
    if LOCK.exists():
        if json.loads(LOCK.read_text(encoding="utf-8")) != payload:
            raise ValueError("Regional protocol differs from the existing pre-run lock")
    else:
        LOCK.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def set_font():
    path = Path("C:/Windows/Fonts/msyh.ttc")
    if path.exists():
        fontManager.addfont(path)
        plt.rcParams["font.family"] = FontProperties(fname=path).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def figures(summary, scores):
    set_font()
    scenarios = ["N0", "统一候选", "分区路由"]
    colors = ["#b87938", "#86b3ad", "#16756e"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    x = np.arange(len(SITES)); width = .24
    for j, (scenario, color) in enumerate(zip(scenarios, colors)):
        site_ids = [s["id"] for s in SITES]
        block = summary[summary.scenario == scenario].set_index("site").loc[site_ids]
        axes[0].bar(x + (j-1)*width, block.rmse, width, color=color, label=scenario)
        axes[1].bar(x + (j-1)*width, block.rmse_ratio_to_n0, width, color=color, label=scenario)
    for ax in axes:
        ax.set_xticks(x, [s["id"] for s in SITES])
        ax.grid(axis="y", color="#dce5e5", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel("留出期 RMSE (mg/m³)")
    axes[0].set_title("绝对误差", loc="left")
    axes[1].axhline(1., color="#7f77dd", linestyle="--")
    axes[1].set_ylabel("RMSE / N0")
    axes[1].set_title("相对 N0（小于 1 为改善）", loc="left")
    fig.suptitle("分区路由与统一候选的空间对照", x=.04, ha="left", fontsize=14)
    fig.text(.04, .90, "分区只使用率定期环境特征；副热带与西缘采用 N0 保护策略，不宣称已修复其过程缺陷。", fontsize=9, color="#4d6770")
    fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.14, wspace=.18)
    fig.savefig(OUT / f"{TAG}九点误差对比.png", dpi=200)
    plt.close(fig)


def main():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    verify_rules()
    with SOURCE.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    lock_protocol(sha)
    rows, series, checks_all = [], [], {}
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        for site in SITES:
            point = ds.sel(longitude=site["lon"], latitude=site["lat"])
            features = features_for(point)
            key, rule = classify(features)
            forcing, drivers = prepare_drivers(point, site["lat"])
            dates = pd.DatetimeIndex(forcing.index)
            obs = observation(point, "2002", "2025")
            recipes = {"N0": {"exchange_days": 60., "c_chl": 50., "kd_scale": 1.},
                       "统一候选": {"exchange_days": 180., "c_chl": 100., "kd_scale": .4},
                       "分区路由": rule["recipe"]}
            for scenario, recipe in recipes.items():
                pred, frame, checks = integrate_recipe(drivers, dates, recipe)
                checks_all[f"{site['id']}_{scenario}"] = checks
                series.append(pd.DataFrame({"site": site["id"], "region": key, "scenario": scenario,
                                            "model": pred, "satellite": obs,
                                            "PS": frame.PS, "PL": frame.PL,
                                            "gpp_ps": frame.gpp_ps, "gpp_pl": frame.gpp_pl}).rename_axis("month").reset_index())
                for period, (first, last) in PERIODS.items():
                    rows.append({"site": site["id"], "longitude": site["lon"], "latitude": site["lat"],
                                 "region": key, "region_name": rule["name"], "scenario": scenario,
                                 **recipe, "period": period, **metrics(pred.loc[first:last], obs.loc[first:last])})
                print(f"{site['id']} {key} {scenario}: 留出 RMSE={rows[-1]['rmse']:.4f}", flush=True)
    scores = pd.DataFrame(rows)
    hold = scores[scores.period == "test"].copy()
    base = hold[hold.scenario == "N0"].set_index("site").rmse
    hold["rmse_ratio_to_n0"] = hold.rmse / hold.site.map(base)
    summary = hold.groupby("scenario").agg(sites=("site", "nunique"),
        improved=("rmse_ratio_to_n0", lambda s: int((s < 1).sum())),
        median_ratio=("rmse_ratio_to_n0", "median"), mean_ratio=("rmse_ratio_to_n0", "mean"),
        mean_rmse=("rmse", "mean"))
    region_summary = hold.groupby(["region", "scenario"]).agg(
        sites=("site", "nunique"), mean_rmse=("rmse", "mean"),
        mean_ratio_to_n0=("rmse_ratio_to_n0", "mean"), mean_bias=("bias", "mean"))
    scores.to_csv(OUT / f"{TAG}分时段指标.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    hold.to_csv(OUT / f"{TAG}留出期汇总.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    summary.to_csv(OUT / f"{TAG}迁移汇总.csv", encoding="utf-8-sig", float_format="%.9g")
    region_summary.to_csv(OUT / f"{TAG}分区汇总.csv", encoding="utf-8-sig", float_format="%.9g")
    pd.concat(series, ignore_index=True).to_csv(OUT / f"{TAG}逐月.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    figures(hold, scores)
    report = {"protocol": PROTOCOL, "source_sha256": sha, "checks": checks_all,
              "spatial_summary": summary.reset_index().to_dict(orient="records"),
              "regional_summary": region_summary.reset_index().to_dict(orient="records"),
              "limitations": ["Subtropical extinction is not repaired; N0 fallback prevents further damage",
                              "West-margin horizontal transport remains unresolved; N0 fallback is a safeguard",
                              "Kd x 0.4 still lacks independent optical constraint"],
              "seconds": round(perf_counter()-start, 2)}
    (OUT / f"{TAG}结论.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("\n", summary.round(4).to_string(), flush=True)
    print("\n", region_summary.round(4).to_string(), flush=True)
    print(hold[hold.scenario == "分区路由"][["site", "region", "rmse", "rmse_ratio_to_n0", "bias"]].round(5).to_string(index=False), flush=True)
    print(f"用时 {report['seconds']:.1f} 秒", flush=True)


if __name__ == "__main__":
    main()
