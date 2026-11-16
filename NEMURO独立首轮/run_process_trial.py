"""Factorial experiment on nutrient entrainment and daylight shape."""

import json
from pathlib import Path

from run_first_trial import (
    DEFAULT_VMAX_L, EXCHANGE_DAYS, OUT, PERIODS, SOURCE, STEP,
    metrics, observation, prepare_drivers, simulation,
)
from run_nutrient_trial import DENSITY_KG_M3, PROFILES
from nemuro_box import mixed_layer_light
import numpy as np
import pandas as pd
import xarray as xr


PROTOCOL = Path(__file__).with_name("过程对照协议.json")
SCENARIOS = (
    ("default", False, False),
    ("profile_entrainment", True, False),
    ("diel_light", False, True),
    ("combined", True, True),
)


def entrained_concentration(profiles, depths, dates):
    previous = np.r_[depths[11], depths[:-1]]
    increase = np.maximum(depths - previous, 0)
    incoming = np.zeros((len(dates), 2))
    for column, nutrient in enumerate(("nitrate", "silicate")):
        for month in range(1, 13):
            block = profiles[(profiles.nutrient == nutrient) & (profiles.month == month)].sort_values("depth_m")
            z, concentration = block[["depth_m", "micromol_kg"]].to_numpy().T
            for i in np.flatnonzero((dates.month == month) & (increase > 0)):
                top, base = previous[i], depths[i]
                if not z[0] <= top < base <= z[-1]:
                    raise ValueError(f"{nutrient} month {month}, profile does not cover {top:g}–{base:g} m")
                first = np.searchsorted(z, top, side="right") - 1
                last = np.searchsorted(z, base)
                knots, values = z[first:last + 1], concentration[first:last + 1]
                if not np.isfinite(values).all() or ((values < 0) | (values >= 1000)).any():
                    raise ValueError(f"{nutrient} month {month}, invalid concentrations in entrained layer")
                levels = np.r_[top, knots[(knots > top) & (knots < base)], base]
                y = np.interp(levels, knots, values)
                integral = np.sum(np.diff(levels) * (y[:-1] + y[1:]) / 2)
                incoming[i, column] = integral / increase[i] * DENSITY_KG_M3 / 1000
    return incoming, increase


def verify_light(drivers):
    nodes, weights = np.polynomial.legendre.leggauss(64)
    factors = (np.pi / 2) * np.sin(np.pi * (nodes + 1) / 2)
    worst = 0.0
    for forcing in drivers:
        par, daylight = forcing[2:4]
        for biomass in (0.0, .5, 2.0):
            optical_depth = (.04 + .04 * biomass) * forcing[1]
            ratios = par / (daylight * 104.7) * factors
            response = np.e * (np.exp(-ratios * np.exp(-optical_depth)) - np.exp(-ratios)) / optical_depth
            reference = daylight * np.dot(weights / 2, response)
            worst = max(worst, abs(reference - mixed_layer_light(par, daylight, optical_depth, True)))
    if worst >= 2e-5:
        raise ValueError(f"Daylight quadrature failed: {worst}")
    return worst


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    site = next(s for s in protocol["sites"] if s["id"] == protocol["first_experiment_site"])
    if site["role"] != "development":
        raise ValueError("This process experiment must run at a development site")
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=site["lon"], latitude=site["lat"])
        forcing, baseline = prepare_drivers(point, site["lat"])
        obs = observation(point, "2002", "2025")

    dates = pd.DatetimeIndex(forcing.index)
    profiles = pd.read_csv(PROFILES)
    if set(zip(profiles.longitude, profiles.latitude)) != {(site["lon"], site["lat"])}:
        raise ValueError("Nutrient profile coordinates do not match the development site")
    incoming, deepening = entrained_concentration(profiles, forcing.mld.to_numpy(), dates)
    augmented = np.column_stack((baseline, incoming))
    light_error = verify_light(baseline)
    result = pd.DataFrame({"month": dates, "mixed_layer_depth_m": forcing.mld.to_numpy(),
                           "deepening_m": deepening, "satellite_chla": obs.reindex(dates).to_numpy()})
    rows = []
    diagnostics = {}
    fields = ("chlorophyll", "PS", "PL", "NO3", "NH4", "Si", "gpp_ps", "gpp_pl", "grazing_ps",
              "grazing_pl", "light_limitation", "nutrient_lim_ps", "nutrient_lim_pl",
              "net_n_exchange_export", "net_si_exchange_export")
    for scenario, new_supply, diel in SCENARIOS:
        drivers = augmented if new_supply else baseline
        model, checks = simulation(drivers, dates, DEFAULT_VMAX_L, diel_light=diel)
        for stage, (start, end) in PERIODS.items():
            rows.append({"scenario": scenario, "period": "diagnostic_2020_2025" if stage == "test" else stage,
                         **metrics(model.chlorophyll.loc[start:end], obs.loc[start:end]), **checks})
        for field in fields:
            result[f"{scenario}_{field}"] = model[field].to_numpy()
        supply = incoming if new_supply else baseline[:, 4:6]
        for column, (chemical, state) in enumerate((("nitrate", "NO3"), ("silicate", "Si"))):
            result[f"{scenario}_{chemical}_entrained_mmol_m2"] = deepening * supply[:, column]
            result[f"{scenario}_{chemical}_exchange_mmol_m3_day"] = (
                baseline[:, 4 + column] - model[state].to_numpy()
            ) / EXCHANGE_DAYS
        finer, _ = simulation(drivers, dates, DEFAULT_VMAX_L, step=STEP / 2, diel_light=diel)
        step_error = float(abs(model.chlorophyll - finer.chlorophyll).max())
        if step_error >= .01:
            raise ValueError(f"Time step sensitivity exceeded tolerance: {scenario}, {step_error}")
        diagnostics[scenario] = {"max_step_halving_chl_change": step_error}

    old = pd.read_csv(OUT / "逐月模拟与过程通量.csv", parse_dates=["month"]).set_index("month")
    default_error = float(abs(result.default_chlorophyll.to_numpy() - old.loc[dates, "chl_default"]).max())
    if default_error >= 1e-7:
        raise ValueError(f"Previous baseline failed to reproduce: {default_error}")
    summary = pd.DataFrame(rows)
    result.to_csv(OUT / "过程对照逐月数据.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    summary.to_csv(OUT / "过程对照指标.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    (OUT / "过程对照数值校验.json").write_text(
        json.dumps({"baseline_max_change": default_error, "light_quadrature_max_difference": light_error,
                    "scenarios": diagnostics}, indent=2), encoding="utf-8"
    )
    print(summary[["scenario", "period", "n", "rmse", "model_peak_month", "model_seasonal_amplitude"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
