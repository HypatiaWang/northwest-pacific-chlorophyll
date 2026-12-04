"""Run a fixed first calibration, then score the held-out observations."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "数据准备"
SOURCE = DATA / "验证产物" / "西北太平洋月网格.nc"
OUT = ROOT / "结果"
sys.path.insert(0, str(DATA / ".deps"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import pandas as pd
import xarray as xr

from nemuro_box import CHLA_PER_N, DEFAULT_ECOLOGY, DEFAULT_VMAX_L, DIAG_NAMES, STATE_NAMES, integrate, rhs


LON, LAT = 144.5, 34.5
PERIODS = {"calibration": ("2002", "2014"), "validation": ("2015", "2019"), "test": ("2020", "2025")}
V_MAX = (.56, .68, DEFAULT_VMAX_L, .92, 1.04)
EXCHANGE_DAYS = 60.0
STEP = .125


def store(name, obj):
    path = OUT / name
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def prepare_drivers(point, latitude=LAT):
    terms = point[["sst", "mld", "par", "no3", "si"]].sel(time=slice("2001", "2025")).to_dataframe()
    if len(terms) != 300 or not np.isfinite(terms.to_numpy()).all():
        raise ValueError("Baseline requires 300 complete months of physical and surface nutrient inputs.")
    if (terms.mld <= 0).any() or (terms[["par", "no3", "si"]] < 0).any().any():
        raise ValueError("Invalid mixed-layer depth or concentration in forcing.")
    t = pd.DatetimeIndex(terms.index)
    reference = terms.loc["2002":"2014", ["no3", "si"]].groupby(lambda v: v.month).mean()
    declination = .409 * np.sin(2 * np.pi / 365 * (t.dayofyear + 14) - 1.39)
    daylight = np.arccos(np.clip(-np.tan(np.deg2rad(latitude)) * np.tan(declination), -1, 1)) / np.pi
    terms["daylight_fraction"] = daylight
    terms["boundary_nitrate_scenario"] = reference.loc[t.month, "no3"].to_numpy()
    terms["boundary_silicate_scenario"] = reference.loc[t.month, "si"].to_numpy()
    terms["days"] = t.days_in_month
    needed = ["sst", "mld", "par", "daylight_fraction", "boundary_nitrate_scenario",
              "boundary_silicate_scenario", "days"]
    return terms, terms[needed].to_numpy()


def observation(point, first, last):
    block = point[["satellite_chla", "satellite_coverage"]].sel(time=slice(first, last)).load()
    obs = block.satellite_chla.where((block.satellite_coverage >= .5) & (block.satellite_chla > 0))
    return pd.Series(obs.values, index=pd.DatetimeIndex(block.time.values), name="satellite_chla")


def simulation(drivers, dates, value, step=STEP, diel_light=False, ecology=DEFAULT_ECOLOGY):
    states, diagnostics, checks = integrate(drivers, value, EXCHANGE_DAYS, step, diel_light, ecology)
    if not np.isfinite(states).all() or not np.isfinite(diagnostics).all():
        raise ValueError(f"Non-finite integration at {value:g} d-1")
    if checks[0] < -1e-8 or checks[1] > 1e-8:
        raise ValueError(f"Negative state or failed material budget at {value:g} d-1: {checks}")
    df = pd.DataFrame(np.hstack([states, diagnostics]), index=dates, columns=STATE_NAMES + DIAG_NAMES)
    df["chlorophyll"] = CHLA_PER_N * (df.PS + df.PL)
    return df, dict(zip(("min_state", "max_monthly_budget_residual", "spinup_cycles", "spinup_state_change"),
                        (float(n) for n in checks)))


def metrics(pred, observed):
    vals = pd.concat([pred.rename("model"), observed.rename("satellite")], axis=1).dropna()
    delta = vals.model - vals.satellite
    g = vals.groupby(vals.index.month).mean()
    return {"n": len(vals), "rmse": float(np.sqrt((delta ** 2).mean())),
            "mae": float(delta.abs().mean()), "bias": float(delta.mean()),
            "model_peak_month": int(g.model.idxmax()), "satellite_peak_month": int(g.satellite.idxmax()),
            "model_seasonal_amplitude": float(g.model.max() - g.model.min()),
            "satellite_seasonal_amplitude": float(g.satellite.max() - g.satellite.min())}


def verify_flux():
    rng = np.random.default_rng(20261115)
    errors = []
    for _ in range(20):
        state = rng.uniform(.01, 3, 11)
        dx, flux = rhs(state, np.array([20., 60., 70., .5, 3., 6., 31.]), DEFAULT_VMAX_L, EXCHANGE_DAYS)
        errors.append(max(abs(dx[:9].sum() - flux[-2]), abs(dx[9] + dx[10] + 2*dx[1] - flux[-1])))
    bound = max(errors)
    if bound > 1e-11:
        raise ValueError(f"Flux balance failed: {bound}")
    return bound


def figures(result, obs, chosen):
    msyh = Path("C:/Windows/Fonts/msyh.ttc")
    if msyh.exists():
        fontManager.addfont(msyh)
        plt.rcParams["font.family"] = FontProperties(fname=msyh).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 6.35), sharex=True)
    fig.suptitle("西北太平洋单点生态模型首轮试验", fontsize=16, x=.11, ha="left", y=.97)
    fig.text(.11, .908, "144.5°E、34.5°N  |  2020–2025 年留出期  |  表层营养盐气候态边界情景",
             fontsize=9.3, color="#4d6770")
    colors = {"obs": "#253c4b", "base": "#995e3f", "selected": "#16756e"}
    holdout = result.loc["2020":"2025"]
    top.plot(obs.loc["2020":"2025"], color=colors["obs"], label="卫星观测", linewidth=1.8)
    top.plot(holdout.chl_default, color=colors["base"], linestyle="--",
             label=f"默认 VmaxL={DEFAULT_VMAX_L:.2f} /日", linewidth=1.65)
    top.plot(holdout.chl_selected, color=colors["selected"],
             label=f"验证入选 VmaxL={chosen:.2f} /日", linewidth=1.75)
    top.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5)
    top.set_ylabel("叶绿素 a (mg/m³)")
    top.set_title("同点卫星与模拟", loc="left", fontsize=10.5)
    bottom.plot(holdout.gpp_pl_default, linestyle="--", color=colors["base"], linewidth=1.65)
    bottom.plot(holdout.gpp_pl_selected, color=colors["selected"], linewidth=1.75)
    bottom.set_ylabel("总生产 (mmol N/m³/日)")
    bottom.set_title("大型浮游植物总生产", loc="left", fontsize=10.5)
    bottom.set_xlabel("年份")
    for ax in (top, bottom):
        ax.grid(axis="y", color="#dce5e5", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-31"))
    fig.subplots_adjust(left=.11, right=.975, top=.82, bottom=.11, hspace=.30)
    fig.savefig(OUT / "留出期叶绿素与大型浮游植物生产.png", dpi=200)
    plt.close(fig)


def main():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    with SOURCE.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    store("实验协议.json", {
        "source_sha256": sha, "coordinate": [LON, LAT], "dates": PERIODS,
        "operator_mg_chla_per_mmol_n": CHLA_PER_N,
        "candidate_vmax_l_per_day": V_MAX, "selection": "lowest 2015–2019 RMSE, ties to default",
        "observation_mask": "positive satellite Chl-a and satellite cell area fraction >= 0.5",
        "exchange_days_scenario": EXCHANGE_DAYS, "step_days": STEP,
        "boundary": "monthly climatology of 2002–2014 surface PISCES nitrate and silicate",
        "adaptation": {
            "architecture": "11-state mixed-layer box based on Kishi et al. 2007, Appendix A and Table 1",
            "radiation": "measured monthly surface PAR translated to uniform daylight flux then averaged over depth and day",
            "entrainment": "new mixed volume receives climatological nitrate and silicate; other incoming concentrations zero",
            "silica": "silica contained in grazed large phytoplankton goes directly to opal in this box",
            "migration": "seasonal zooplankton migration omitted; horizontal transport omitted",
        },
    })
    budget = verify_flux()
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        forcing, values = prepare_drivers(point)
        dates = pd.DatetimeIndex(forcing.index)
        before_test = dates < "2020"
        earlier_obs = observation(point, "2002", "2019")
        trials = []
        for v in V_MAX:
            prediction, check = simulation(values[before_test], dates[before_test], v)
            print(f"VmaxL={v:.2f} | spin-up {check['spinup_cycles']:.0f} cycles | "
                  f"budget residual {check['max_monthly_budget_residual']:.2g}", flush=True)
            for stage in ("calibration", "validation"):
                a, b = PERIODS[stage]
                trials.append({"stage": stage, "vmax_l_day": v, **metrics(
                    prediction.chlorophyll.loc[a:b], earlier_obs.loc[a:b]), **check})
        best = min((row for row in trials if row["stage"] == "validation"),
                   key=lambda row: (row["rmse"], abs(row["vmax_l_day"] - DEFAULT_VMAX_L)))
        selected = best["vmax_l_day"]
        store("测试前锁定参数.json", {"default_vmax_l_day": DEFAULT_VMAX_L, "selected_vmax_l_day": selected,
                                    "validation_rmse": best["rmse"]})
        test = observation(point, "2020", "2025")
        pisces = point.pisces_chla.sel(time=slice("2001", "2025")).load()
    full_obs = pd.concat([earlier_obs, test])
    baseline, checks_default = simulation(values, dates, DEFAULT_VMAX_L)
    optimal, checks_best = simulation(values, dates, selected)
    halfstep, _ = simulation(values, dates, DEFAULT_VMAX_L, STEP / 2)
    max_step_change = float(abs(baseline.chlorophyll - halfstep.chlorophyll).max())
    if max_step_change > .01:
        raise ValueError(f"Monthly Chl-a changes too much after step halving: {max_step_change:.4g}")
    summary = {}
    for name, model in (("default", baseline), ("selected", optimal)):
        summary[name] = {}
        for stage, (a, b) in PERIODS.items():
            summary[name][stage] = metrics(model.chlorophyll.loc[a:b], full_obs.loc[a:b])
    spring_mask = (dates.year >= 2020) & (dates.month >= 3) & (dates.month <= 6)
    spring_diagnostics = {
        name: {field: float(model.loc[spring_mask, field].mean())
               for field in ("PS", "PL", "gpp_ps", "gpp_pl", "grazing_pl", "light_limitation", "nutrient_lim_pl")}
        for name, model in (("default", baseline), ("selected", optimal))
    }
    result = forcing.join(full_obs).join(pd.Series(pisces.values, index=dates, name="pisces_reference"))
    for key, model in (("default", baseline), ("selected", optimal)):
        result = result.join(model.rename(columns={c: f"{c}_{key}" for c in model.columns}))
    result = result.rename(columns={"chlorophyll_default": "chl_default", "chlorophyll_selected": "chl_selected"})
    result.index.name = "month"
    result.to_csv(OUT / "逐月模拟与过程通量.csv", encoding="utf-8-sig", float_format="%.9g")
    pd.DataFrame(trials).to_csv(OUT / "单参数扫描.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    figures(result, full_obs, selected)
    store("首轮结果.json", {"default_vmax_l_day": DEFAULT_VMAX_L, "selected_vmax_l_day": selected,
                           "coordinate": [LON, LAT], "metrics": summary,
                           "flux_balance_probe": budget, "max_step_halving_chl_change": max_step_change,
                           "default_checks": checks_default, "selected_checks": checks_best,
                           "march_to_june_test_diagnostics": spring_diagnostics,
                           "seconds": perf_counter() - start})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
