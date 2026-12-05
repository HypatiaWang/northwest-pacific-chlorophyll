"""Replay the recorded development experiments and the fixed spatial test."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
sys.path.insert(0, str(REPO / "服务" / "LLM图集"))
from candidate import PARAMS, core, lock, parameters, sha256, solver_fingerprint


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_score(actual, expected):
    if actual["n"] != expected["n"]:
        raise ValueError(f'有效月份不一致：{actual["n"]} / {expected["n"]}')
    for key in ("rmse", "mae", "bias"):
        if not np.isclose(actual[key], expected[key], atol=1e-7, rtol=0):
            raise ValueError(f'{key} 不一致：{actual[key]} / {expected[key]}')


def replay_development(dataset, svc, metrics, observation):
    protocol = read_json(REPO / "实验" / "NEMURO" / "过程对照协议.json")
    sites = [site for site in protocol["sites"] if site["role"] == "development"]
    rounds = []
    directory = EXPERIMENT / "开发试验"
    for version in ("baseline", "round1", "round2"):
        folder = directory / version
        summary = read_json(folder / "summary.json")
        if summary["runner_sha256"] != sha256(directory / "原始运行脚本.py"):
            raise ValueError(f"{version} 原始脚本指纹不一致")
        winner = summary["parameters"]
        eco = (winner["vmax_small"], 1.0, 3.0, winner["grazing_small"])
        scores = pd.read_csv(folder / "逐点评分.csv").set_index(["site", "stage"])
        paired = pd.read_csv(folder / "开发期配对.csv", parse_dates=["month"])
        rounds.append((version, winner["vmax_large"], eco, scores, paired))

    for site in sites:
        point = dataset.sel(longitude=site["lon"], latitude=site["lat"])
        terms, forcing = svc.prepare_drivers(point, site["lat"])
        dates = terms.index[terms.index.year <= 2019]
        reference = observation(point, "2002", "2019")
        for version, vmax, eco, scores, paired in rounds:
            frame, _ = svc.simulation(forcing[:len(dates)], dates, vmax, ecology=eco)
            for stage, start, end in (("calibration", "2002", "2014"), ("development", "2015", "2019")):
                score = metrics(frame.chlorophyll.loc[start:end], reference.loc[start:end])
                verify_score(score, scores.loc[(site["id"], stage)])
            trace = paired[paired.site == site["id"]].set_index("month")
            keys = ["chlorophyll", "gpp_ps", "gpp_pl", "grazing_ps"]
            np.testing.assert_allclose(frame.loc[trace.index, keys], trace[keys], atol=1e-9, rtol=1e-6)
            print(f"通过 {version} / {site['id']}", flush=True)


def replay_holdout(dataset, svc, metrics, observation):
    folder = EXPERIMENT / "独立验证"
    site_file = folder / "独立格点与评分锁定.json"
    registered = read_json(site_file)
    result = read_json(folder / "独立验证结果.json")
    if (result["site_lock_sha256"] != sha256(site_file)
            or registered["parameter_lock_sha256"] != sha256(PARAMS)
            or result["parameter_lock_sha256"] != sha256(PARAMS)
            or registered["selector_sha256"] != sha256(folder / "原始验证脚本.py")):
        raise ValueError("独立验证锁定记录的指纹不一致")
    scores = pd.read_csv(folder / "独立验证逐点指标.csv").set_index(["id", "model"])
    paired = pd.read_csv(folder / "独立验证逐月对照.csv", parse_dates=["month"])
    start, end = registered["scored_period"]
    for site in registered["selected_sites"]:
        point = dataset.sel(longitude=site["lon"], latitude=site["lat"])
        terms, forcing = svc.prepare_drivers(point, site["lat"])
        obs = observation(point, start, end)
        for model in registered["comparison"]:
            vmax, ecology = parameters(model)
            frame, _ = svc.simulation(forcing, terms.index, vmax, ecology=ecology)
            score = metrics(frame.chlorophyll.loc[start:end], obs)
            verify_score(score, scores.loc[(site["id"], model)])
            trace = paired[(paired.site == site["id"]) & (paired.model == model)].set_index("month")
            np.testing.assert_allclose(frame.chlorophyll.loc[trace.index], trace.predicted, atol=1e-9, rtol=1e-6)
            print(f"通过独立验证 {model} / {site['id']}", flush=True)


def main():
    svc = core()
    from run_first_trial import metrics, observation

    if not Path(svc.SOURCE).is_file():
        raise FileNotFoundError(f"请先按项目 README 准备共享月格网：{svc.SOURCE}")
    if lock()["source_sha256"] != sha256(svc.SOURCE) or lock()["solver_sha256"] != solver_fingerprint():
        raise ValueError("共享月格网或模型实现与已锁定版本不一致")
    with xr.open_dataset(svc.SOURCE, engine="h5netcdf") as dataset:
        replay_development(dataset, svc, metrics, observation)
        replay_holdout(dataset, svc, metrics, observation)
    print("36 次模拟复算通过。")


if __name__ == "__main__":
    main()
