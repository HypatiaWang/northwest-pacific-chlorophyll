"""Regional diagnosis beyond the first router.

West: pre-registered Kd x C:Chl grid; select on W3 validation RMSE, replicate on W5.
Subtropics: process settings only (Kd, initial biomass); require a living population
and select on S3 validation RMSE, replicate on S4. No ecology parameter is tuned.
Holdout is scored after all selections are written to disk.
"""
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

from nemuro_box import DEFAULT_ECOLOGY, DEFAULT_VMAX_L, STATE_NAMES, DIAG_NAMES, integrate
from run_first_trial import OUT, PERIODS, SOURCE, STEP, metrics, observation, prepare_drivers
from run_regional_router import TAG as ROUTER_TAG, features_for, classify, set_font

TAG = "分区深化诊断_"
LOCK = OUT / "分区深化诊断_运行前锁定.json"
SITES = [("W3", 132.5, 38.5), ("W5", 130.5, 35.5), ("S3", 167.5, 27.5), ("S4", 158.5, 29.5)]
WEST_GRID = [(kd, c) for kd in (.4, .7, 1., 1.5) for c in (50., 75., 100., 150., 200.)]
SUB_CONFIGS = [
    ("N0", 1., 1., 50), ("kd070", .7, 1., 50), ("kd040", .4, 1., 50),
    ("kd020", .2, 1., 50), ("kd010", .1, 1., 50),
    ("bio01", 1., .1, 50), ("bio10", 1., 10., 50),
]
PROTOCOL = {
    "west_selection_site": "W3", "west_replication_site": "W5",
    "subtropic_selection_site": "S3", "subtropic_replication_site": "S4",
    "west_grid": WEST_GRID, "subtropic_configs": SUB_CONFIGS,
    "selection_metric": "2015-2019 RMSE", "holdout_policy": "scored only after selection file is written",
    "ecology": "fixed defaults", "exchange_days": 60.,
    "viability": "mean 2020-2025 PS+PL > 1e-8 mmol/m3",
}


def run(drivers, dates, kd, bio, ratio):
    states, diags, checks = integrate(drivers, DEFAULT_VMAX_L, 60., STEP, False,
        DEFAULT_ECOLOGY, initial_biomass_scale=bio, kd_scale=kd)
    if not np.isfinite(states).all() or checks[0] < -1e-8 or checks[1] > 1e-8:
        raise ValueError(f"Integration failure {checks}")
    frame = pd.DataFrame(np.hstack([states, diags]), index=dates, columns=STATE_NAMES + DIAG_NAMES)
    pred = (133. / 17.) * 12. / ratio * (frame.PS + frame.PL)
    return pred, frame


def select(rows, id_col, selection_site):
    block = rows[(rows[id_col] == selection_site) & (rows.period == "validation")].copy()
    # Feasible population first, then validation RMSE, then preference for smaller change.
    block["feasible"] = block.mean_phytoplankton_n > 1e-8
    if not block.feasible.any():
        return {"status": "no_viable_candidate", "action": "retain_N0_safeguard"}
    block = block[block.feasible].sort_values(["rmse", "kd_scale", "c_chl"])
    return block.iloc[0].to_dict()


def figures(west, subtrop):
    set_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    w = west[(west.period == "validation") & (west.site == "W3")].pivot(index="kd_scale", columns="c_chl", values="rmse")
    im = axes[0].imshow(w.values, aspect="auto", cmap="YlGnBu_r")
    axes[0].set_xticks(range(len(w.columns)), [f"{v:g}" for v in w.columns])
    axes[0].set_yticks(range(len(w.index)), [f"{v:g}" for v in w.index])
    axes[0].set_xlabel("C:Chl"); axes[0].set_ylabel("Kd 倍数"); axes[0].set_title("西缘 W3 验证期 RMSE")
    fig.colorbar(im, ax=axes[0], label="mg/m³")
    s = subtrop[(subtrop.site == "S3") & (subtrop.period == "validation")]
    axes[1].bar(s.config, s.rmse, color="#16756e")
    axes[1].tick_params(axis="x", rotation=35); axes[1].set_ylabel("验证 RMSE (mg/m³)")
    axes[1].set_title("副热带 S3 过程设定检验"); axes[1].grid(axis="y", color="#dce5e5")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("分区深化诊断：验证期选型", x=.04, ha="left", fontsize=14)
    fig.subplots_adjust(left=.07, right=.99, top=.82, bottom=.22, wspace=.28)
    fig.savefig(OUT / f"{TAG}验证期诊断.png", dpi=200); plt.close(fig)


def main():
    start = perf_counter(); OUT.mkdir(exist_ok=True)
    payload = json.loads(json.dumps(PROTOCOL, ensure_ascii=False))
    if LOCK.exists():
        if json.loads(LOCK.read_text(encoding="utf-8")) != payload:
            raise ValueError("Protocol differs from pre-run lock")
    else:
        LOCK.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    rows, monthly = [], []
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        for sid, lon, lat in SITES:
            point = ds.sel(longitude=lon, latitude=lat)
            features = features_for(point); region, _ = classify(features)
            forcing, drivers = prepare_drivers(point, lat); dates = pd.DatetimeIndex(forcing.index)
            obs = observation(point, "2002", "2025")
            configs = [(f"kd{kd:g}_c{c:g}", kd, 1., c) for kd, c in WEST_GRID] if region == "west" else SUB_CONFIGS
            for name, kd, bio, ratio in configs:
                pred, frame = run(drivers, dates, kd, bio, ratio)
                viable = float(frame.loc["2020":"2025", ["PS", "PL"]].sum(axis=1).mean()) > 1e-8
                monthly.append(pd.DataFrame({"site": sid, "config": name, "kd_scale": kd,
                    "initial_biomass_scale": bio, "c_chl": ratio, "model": pred, "satellite": obs,
                    "PS": frame.PS, "PL": frame.PL, "gpp_ps": frame.gpp_ps, "gpp_pl": frame.gpp_pl,
                    "grazing_ps": frame.grazing_ps, "grazing_pl": frame.grazing_pl,
                    "respiration_ps": frame.respiration_ps, "respiration_pl": frame.respiration_pl,
                    "mortality_ps": frame.mortality_ps, "mortality_pl": frame.mortality_pl,
                    "light_limitation": frame.light_limitation,
                    "nutrient_lim_ps": frame.nutrient_lim_ps, "nutrient_lim_pl": frame.nutrient_lim_pl,
                    "NO3": frame.NO3, "Si": frame.Si, "viable": viable}).rename_axis("month").reset_index())
                for period, (first, last) in PERIODS.items():
                    rows.append({"site": sid, "region": region, "config": name, "kd_scale": kd,
                        "initial_biomass_scale": bio, "c_chl": ratio, "period": period,
                        "mean_phytoplankton_n": float(frame.loc[first:last, ["PS", "PL"]].sum(axis=1).mean()),
                        "mean_gpp": float(frame.loc[first:last, ["gpp_ps", "gpp_pl"]].sum(axis=1).mean()),
                        "mean_grazing": float(frame.loc[first:last, ["grazing_ps", "grazing_pl"]].sum(axis=1).mean()),
                        "mean_respiration": float(frame.loc[first:last, ["respiration_ps", "respiration_pl"]].sum(axis=1).mean()),
                        "mean_mortality": float(frame.loc[first:last, ["mortality_ps", "mortality_pl"]].sum(axis=1).mean()),
                        "mean_light_limitation": float(frame.loc[first:last, "light_limitation"].mean()),
                        "mean_nutrient_limitation": float(frame.loc[first:last, ["nutrient_lim_ps", "nutrient_lim_pl"]].mean().mean()),
                        "viable": viable, **metrics(pred.loc[first:last], obs.loc[first:last])})
                print(sid, name, "validation", rows[-2]["rmse"], "test", rows[-1]["rmse"], flush=True)
    scores = pd.DataFrame(rows)
    west = scores[scores.region == "west"].copy(); subtrop = scores[scores.region == "subtropical"].copy()
    west_choice = select(west, "site", "W3"); sub_choice = select(subtrop, "site", "S3")
    # Persist selections before any reported holdout comparison is used for a decision.
    selection = {"west": west_choice, "subtropic": sub_choice,
                 "rule": "validation RMSE with viability; W5/S4 are replication checks"}
    (OUT / f"{TAG}验证期锁定.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    test = scores[scores.period == "test"].copy()
    west_test = test[test.site.isin(["W3", "W5"])].pivot(index="config", columns="site", values="rmse")
    sub_test = test[test.site.isin(["S3", "S4"])].pivot(index="config", columns="site", values="rmse")
    west_test.to_csv(OUT / f"{TAG}西缘留出网格.csv", encoding="utf-8-sig")
    sub_test.to_csv(OUT / f"{TAG}副热带留出汇总.csv", encoding="utf-8-sig")
    scores.to_csv(OUT / f"{TAG}分时段指标.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    pd.concat(monthly, ignore_index=True).to_csv(OUT / f"{TAG}逐月过程.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    figures(west, subtrop)
    report = {"protocol": PROTOCOL, "selection": selection,
              "west_test_at_selected": west_test.loc[west_choice["config"]].to_dict(),
              "subtropic_test_at_selected": (sub_test.loc[sub_choice["config"]].to_dict()
                                               if "config" in sub_choice else sub_choice),
              "seconds": round(perf_counter()-start, 2)}
    (OUT / f"{TAG}结论.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
