"""Download the Northwest Pacific monthly fields and validate every saved slice."""

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "原始数据"
BOUNDS = dict(minimum_longitude=120, maximum_longitude=180,
              minimum_latitude=20, maximum_latitude=55)
PRODUCTS = {
    "pisces": ("cmems_mod_glo_bgc_my_0.25deg_P1M-m", "202406",
               ["chl", "no3", "si", "po4"], "1993-01", 5, True),
    "satellite": ("cmems_obs-oc_glo_bgc-plankton_my_l4-multi-4km_P1M", "202603",
                  ["CHL"], "1997-09", 1, False),
    "glorys": ("cmems_mod_glo_phy_my_0.083deg_P1M-m", "202311",
               ["thetao", "mlotst"], "1993-01", 3, True),
    "sla": ("cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1M-m", "202411",
            ["sla"], "1993-01", 5, False),
}
END = pd.Period("2025-12", freq="M")
PAR_NAME = "ALLSKY_SFC_PAR_TOT"
PAR_ROOT = "https://nasa-power.s3.amazonaws.com"
PAR_SOURCES = (
    ("srb", "1993-01", "2000-12"),
    ("syn1deg", "2001-01", "2025-12"),
)


def validate(path, variables, first, last, depth=False):
    """Check actual dates, field names, coordinates and the shallow layer."""
    with xr.open_dataset(path) as ds:
        missing = set(variables) - set(ds.data_vars)
        if missing:
            raise ValueError(f"missing fields: {sorted(missing)}")
        months = pd.DatetimeIndex(ds.time.values).to_period("M")
        expected = pd.period_range(first, last, freq="M")
        if not months.equals(expected):
            raise ValueError(f"months differ: observed {months}, expected {expected}")
        if depth and (ds.sizes.get("depth") != 1 or float(ds.depth.values[0]) > 1):
            raise ValueError("expected just the native top layer")
        for names, low, high in ((("longitude", "lon"), 120, 180),
                                 (("latitude", "lat"), 20, 55)):
            axis = next(ds[k] for k in names if k in ds.coords)
            if axis.size < 2 or float(axis.min()) < low - 0.001 or float(axis.max()) > high + 0.001:
                raise ValueError(f"unexpected spatial subset: {axis.name}")
        sample = ds[variables[0]]
        indexers = {dim: sorted(set([0, size // 2, size - 1]))
                    for dim, size in sample.sizes.items()}
        sample.isel(indexers).load()


def fetch_cmems(key, first_year, last_year):
    import copernicusmarine as cm

    dataset_id, version, variables, start, block_years, depth = PRODUCTS[key]
    folder = RAW / key
    folder.mkdir(parents=True, exist_ok=True)
    begin = pd.Period(start, freq="M")
    for year in range(begin.year, END.year + 1, block_years):
        if not first_year <= year <= last_year:
            continue
        first = max(begin, pd.Period(f"{year}-01", freq="M"))
        last = min(END, pd.Period(f"{year + block_years - 1}-12", freq="M"))
        target = folder / f"{key}_{first}_{last}.nc"
        if target.exists():
            validate(target, variables, first, last, depth)
            print(f"checked {target.name}", flush=True)
            continue
        partial = folder / f"{target.stem}.partial.nc"
        for attempt in range(3):
            try:
                result = cm.subset(
                    dataset_id=dataset_id, dataset_version=version,
                    variables=variables, **BOUNDS,
                    minimum_depth=0.49 if depth else None,
                    maximum_depth=0.7 if depth else None,
                    start_datetime=f"{first}-01T00:00:00",
                    end_datetime=last.end_time.strftime("%Y-%m-%dT%H:%M:%S"),
                    coordinates_selection_method="inside",
                    output_directory=folder, output_filename=partial.name,
                    netcdf_compression_level=3, overwrite=True, disable_progress_bar=True,
                )
                if result is None:
                    raise RuntimeError("CMEMS returned no subset")
                validate(partial, variables, first, last, depth)
                partial.replace(target)
                target.with_suffix(".json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
                print(f"completed {target.name} ({target.stat().st_size:,} bytes)", flush=True)
                break
            except (OSError, ValueError, RuntimeError) as exc:
                if attempt == 2:
                    raise
                print(f"{key} {first}: retrying after {type(exc).__name__}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))


def fetch_par():
    folder = RAW / "par"
    folder.mkdir(parents=True, exist_ok=True)
    for source, start, end in PAR_SOURCES:
        target = folder / f"par_{source}_{start}_{end}.nc"
        first, last = pd.Period(start, freq="M"), pd.Period(end, freq="M")
        if target.exists():
            validate(target, [PAR_NAME], first, last)
            print(f"checked {target.name}", flush=True)
            continue
        url = f"{PAR_ROOT}/{source}/temporal/power_{source}_monthly_temporal_utc.zarr"
        partial = folder / f"{target.stem}.partial.nc"
        with xr.open_zarr(url, consolidated=True, chunks={}) as store:
            field = store[[PAR_NAME]].sel(time=slice(start, end), lon=slice(120, 180))
            latitude = field.lat.values
            band = slice(20, 55) if latitude[0] < latitude[-1] else slice(55, 20)
            field = field.sel(lat=band).load()
        field[PAR_NAME].encoding = {}
        field.attrs.update(source_store=url, source_segment=source)
        field.to_netcdf(partial)
        validate(partial, [PAR_NAME], first, last)
        partial.replace(target)
        target.with_suffix(".json").write_text(
            json.dumps({"source": url, "variable": PAR_NAME,
                        "start": start, "end": end, "bounds": BOUNDS}, indent=2),
            encoding="utf-8",
        )
        print(f"completed {target.name} ({target.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=[*PRODUCTS, "par"])
    parser.add_argument("--first-year", type=int, default=1993)
    parser.add_argument("--last-year", type=int, default=2025)
    args = parser.parse_args()
    if args.product == "par":
        fetch_par()
    else:
        fetch_cmems(args.product, args.first_year, args.last_year)
