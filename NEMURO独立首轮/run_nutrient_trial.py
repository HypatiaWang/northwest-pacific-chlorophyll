"""Compare observed-climatology nutrient boundaries with the first experiment."""

from concurrent.futures import ThreadPoolExecutor
import re
from urllib.parse import quote
from urllib.request import urlopen

from run_first_trial import (
    DEFAULT_VMAX_L, LAT, LON, OUT, PERIODS, SOURCE,
    metrics, observation, prepare_drivers, simulation,
)
import numpy as np
import pandas as pd
import xarray as xr


SERVER = "https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA"
PROFILES = OUT / "WOA23单点营养盐剖面.csv"
DENSITY_KG_M3 = 1025.0


def fetch_profile(task):
    variable, code, month = task
    field = f"{code}_an"
    source = f"{SERVER}/{variable}/netcdf/all/1.00/woa23_all_{code}{month:02d}_01.nc"
    latitude_index = int(LAT + 89.5)
    longitude_index = int(LON + 179.5)
    query = f"depth[0:1:32],{field}[0][0:1:32][{latitude_index}][{longitude_index}]"
    url = f"{source}.ascii?{quote(query, safe=':,')}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=12) as response:
                body = response.read().decode()
            break
        except OSError:
            if attempt == 2:
                raise
    array = body.split("---------------------------------------------", maxsplit=1)[1]
    blocks = dict(block.split("\n", maxsplit=1) for block in array.strip().split("\n\n"))
    longitude = float(blocks[f"{field}.lon[1]"])
    latitude = float(blocks[f"{field}.lat[1]"])
    if (longitude, latitude) != (LON, LAT):
        raise ValueError(f"Unexpected WOA23 location: {(longitude, latitude)}")
    depths = np.fromstring(blocks["depth[33]"], sep=",")
    values = blocks[f"{field}.{field}[1][33][1][1]"]
    rows = re.findall(r"^\[0\]\[(\d+)\]\[0\],\s*(\S+)", values, re.MULTILINE)
    if [int(index) for index, _ in rows] != list(range(len(depths))) or len(depths) != 33:
        raise ValueError(f"Incomplete WOA23 profile: {url}")
    return [
        dict(month=month, nutrient=variable, depth_m=z, micromol_kg=float(value),
             latitude=latitude, longitude=longitude, source_url=url)
        for z, (_, value) in zip(depths, rows)
    ]


def download():
    tasks = [(variable, code, month) for variable, code in (("nitrate", "n"), ("silicate", "i"))
             for month in range(1, 13)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        profiles = pd.DataFrame(row for result in pool.map(fetch_profile, tasks) for row in result)
    profiles.to_csv(PROFILES, index=False, encoding="utf-8-sig")
    print(f"Saved {len(profiles)} levels from 24 monthly profiles.", flush=True)


def boundary_value(profiles, nutrient, month, depth):
    block = profiles[(profiles.nutrient == nutrient) & (profiles.month == month)].sort_values("depth_m")
    z = block.depth_m.to_numpy()
    y = block.micromol_kg.to_numpy()
    if len(z) < 2 or not z[0] <= depth <= z[-1]:
        raise ValueError(f"{nutrient} month {month}, requested depth {depth} m is outside the profile")
    # Interpolate only across valid adjacent samples, with no extrapolation.
    right = np.searchsorted(z, depth)
    left = right if z[right] == depth else right - 1
    if not (np.isfinite(y[[left, right]]).all() and ((y[[left, right]] >= 0) & (y[[left, right]] < 1000)).all()):
        raise ValueError(f"{nutrient} month {month}, invalid input bracketing {depth} m")
    return np.interp(depth, z[left:right + 1], y[left:right + 1]) * DENSITY_KG_M3 / 1000


def main():
    OUT.mkdir(exist_ok=True)
    if not PROFILES.is_file():
        download()
    profiles = pd.read_csv(PROFILES)
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        point = ds.sel(longitude=LON, latitude=LAT)
        forcing, baseline = prepare_drivers(point)
        obs = observation(point, "2002", "2025")
    dates = pd.DatetimeIndex(forcing.index)
    inputs = {"PISCES_surface": baseline}
    for scenario, depths in (("WOA23_surface", np.zeros(len(dates))),
                             ("WOA23_layer_base", forcing.mld.to_numpy())):
        values = baseline.copy()
        for column, nutrient in ((4, "nitrate"), (5, "silicate")):
            values[:, column] = [boundary_value(profiles, nutrient, m, z)
                                 for m, z in zip(dates.month, depths)]
        inputs[scenario] = values

    rows = []
    result = pd.DataFrame({"mld_m": forcing.mld, "satellite_chla": obs}, index=dates)
    result.index.name = "month"
    for scenario, values in inputs.items():
        model, checks = simulation(values, dates, DEFAULT_VMAX_L)
        result[f"{scenario}_boundary_NO3"] = values[:, 4]
        result[f"{scenario}_boundary_Si"] = values[:, 5]
        for field in ("chlorophyll", "NO3", "Si", "gpp_ps", "gpp_pl", "nutrient_lim_pl"):
            result[f"{scenario}_{field}"] = model[field]
        for stage, (start, end) in PERIODS.items():
            rows.append({"scenario": scenario, "period": stage,
                         **metrics(model.chlorophyll.loc[start:end], obs.loc[start:end]), **checks})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "营养盐边界对照指标.csv", index=False, encoding="utf-8-sig")
    result.to_csv(OUT / "营养盐边界逐月对照.csv", encoding="utf-8-sig", float_format="%.9g")
    print(scores[["scenario", "period", "n", "rmse", "model_peak_month", "satellite_peak_month",
                  "model_seasonal_amplitude"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
