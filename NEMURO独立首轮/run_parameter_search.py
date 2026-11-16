"""Sensitivity screening and equal-budget search on development sites."""

from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

from run_first_trial import (
    DEFAULT_ECOLOGY, DEFAULT_VMAX_L, OUT, SOURCE, metrics, observation, prepare_drivers, simulation,
)
from run_process_trial import PROTOCOL
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import xarray as xr


PARAMETERS = ("vmax_large", "vmax_small", "k_no3_small", "k_no3_large", "grazing_small")
DEFAULT = np.array((DEFAULT_VMAX_L, *DEFAULT_ECOLOGY))
SPAN = .25
BUDGET = 12
SHARED = 4
SEEDS = (17, 28, 39)
CALIBRATION = slice("2002", "2014")
VALIDATION = slice("2015", "2019")


def read_sites():
    plan = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    data = {}
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        for site in plan["sites"]:
            if site["role"] == "development":
                p = ds.sel(longitude=site["lon"], latitude=site["lat"])
                f, drivers = prepare_drivers(p, site["lat"])
                dates = pd.DatetimeIndex(f.index)
                obs = observation(p, "2002", "2019")
                if obs.loc[CALIBRATION].notna().sum() < 120 or obs.loc[VALIDATION].notna().sum() < 48:
                    raise ValueError(f"Insufficient observations on development site {site['id']}")
                data[site["id"]] = (drivers[dates.year <= 2019], dates[dates.year <= 2019], obs)
    return data


def run_site(item, params, full):
    site, (inputs, dates, obs) = item
    # A calibration objective cannot read or use later observations.
    valid = np.ones(len(dates), dtype=bool) if full else dates.year <= 2014
    df, _ = simulation(inputs[valid], dates[valid], float(params[0]), ecology=tuple(map(float, params[1:])))
    result = {"site": site, "calibration_rmse": metrics(df.chlorophyll.loc[CALIBRATION],
                                                         obs.loc[CALIBRATION])["rmse"]}
    if full:
        score = metrics(df.chlorophyll.loc[VALIDATION], obs.loc[VALIDATION])
        result.update(validation_rmse=score["rmse"], validation_peak=score["model_peak_month"],
                      satellite_peak=score["satellite_peak_month"])
    return result


def gp_candidate(past, errors, candidates):
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=.35, nu=2.5), optimizer=None, normalize_y=True, alpha=1e-6
    )
    gp.fit(past, errors)
    mean, sigma = gp.predict(candidates, return_std=True)
    improvement = min(errors) - mean - .001
    z = improvement / np.maximum(sigma, 1e-12)
    expected = improvement * ndtr(z) + sigma * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
    return candidates[int(np.argmax(expected))]


def main():
    started = perf_counter()
    sites = read_sites()
    run_site(next(iter(sites.items())), DEFAULT, False)  # Compile before spawning workers.
    sensitivity, trace, final_scores = [], [], []
    with ThreadPoolExecutor(max_workers=4) as workers:
        def evaluate(parameters, full=False):
            return pd.DataFrame(workers.map(lambda item: run_site(item, parameters, full), sites.items())).set_index("site")

        baseline = evaluate(DEFAULT, full=True)
        for i, name in enumerate(PARAMETERS):
            for scale in (1 - SPAN, 1 + SPAN):
                params = DEFAULT.copy()
                params[i] *= scale
                scores = evaluate(params)
                for site, row in scores.iterrows():
                    ratio = row.calibration_rmse / baseline.loc[site, "calibration_rmse"]
                    sensitivity.append({"parameter": name, "relative_input": scale, "site": site,
                                        "calibration_rmse": row.calibration_rmse,
                                        "relative_rmse_change": ratio - 1})
        screen = pd.DataFrame(sensitivity)
        screen["abs_change"] = screen.relative_rmse_change.abs()
        ranking = screen.groupby("parameter").abs_change.mean().sort_values(ascending=False)
        chosen = tuple(ranking.index[:3])
        selected = [PARAMETERS.index(n) for n in chosen]
        print(f"Sensitivity ranking: {ranking.to_dict()}", flush=True)

        for seed in SEEDS:
            initial = np.random.default_rng(seed).random((SHARED, len(chosen)))
            for method in ("random", "bayes"):
                rng = np.random.default_rng(seed + 1000)
                points, scores = [], []
                for i in range(BUDGET):
                    if i < SHARED:
                        proposal = initial[i]
                    elif method == "random":
                        proposal = rng.random(len(chosen))
                    else:
                        proposal = gp_candidate(points, scores, rng.random((512, len(chosen))))
                    params = DEFAULT.copy()
                    params[selected] *= 1 - SPAN + 2 * SPAN * proposal
                    fit = evaluate(params)
                    loss = float((fit.calibration_rmse / baseline.calibration_rmse).mean())
                    points.append(proposal)
                    scores.append(loss)
                    trace.append({"method": method, "seed": seed, "iteration": i + 1, "loss": loss,
                                  "best_loss": min(scores), **dict(zip(PARAMETERS, params))})
                best = trace[len(trace) - BUDGET + int(np.argmin(scores))]
                params = np.array([best[n] for n in PARAMETERS])
                result = evaluate(params, full=True).reset_index()
                final_scores.append(result.assign(method=method, seed=seed))
                print(f"{method} seed={seed}: calibration ratio {min(scores):.4f}, "
                      f"validation ratio {np.mean(result.validation_rmse.to_numpy() / baseline.validation_rmse):.4f}",
                      flush=True)
    final = pd.concat([baseline.reset_index().assign(method="default", seed=0), *final_scores], ignore_index=True)
    screen.to_csv(OUT / "多点参数灵敏度.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trace).to_csv(OUT / "同预算参数搜索轨迹.csv", index=False, encoding="utf-8-sig")
    final.to_csv(OUT / "同预算参数搜索评价.csv", index=False, encoding="utf-8-sig")
    (OUT / "参数搜索协议与摘要.json").write_text(json.dumps({
        "sites": list(sites), "screening": "mean absolute fractional change in site RMSE under one-at-a-time +/-25%",
        "ranking": ranking.to_dict(), "parameters": chosen, "evaluations_per_method_per_seed": BUDGET,
        "shared_initial_evaluations": SHARED, "seeds": SEEDS, "calibration_years": [2002, 2014],
        "validation_years": [2015, 2019], "objective": "site-equal mean RMSE divided by that site's default RMSE",
        "seconds": perf_counter() - started,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
