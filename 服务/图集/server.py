"""Local, read-only atlas server backed by the prepared monthly NetCDF."""

import argparse
import csv
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent

import numpy as np
import xarray as xr


SOURCE = ROOT.parents[1] / "数据准备" / "验证产物" / "model_monthly.nc"
FIELDS = ["pisces_chla", "satellite_chla", "satellite_coverage"]
ASSETS = {
    "/": ROOT / "web/index.html",
    "/atlas.css": ROOT / "web/atlas.css",
    "/atlas.js": ROOT / "web/atlas.js",
    "/land.json": ROOT / "assets/land.json",
    "/atlas.json": ROOT / "results/atlas.json",
    "/monthly.csv": ROOT / "results/分区逐月评价.csv",
    "/seasonal.csv": ROOT / "results/分区季节循环.csv",
    "/annual.csv": ROOT / "results/分区年度距平.csv",
    "/drivers.csv": ROOT / "results/环境变量距平.csv",
}


def nc():
    return xr.open_dataset(SOURCE, engine="h5netcdf")


@lru_cache(maxsize=1)
def metadata():
    with nc() as ds:
        lat, lon = ds.latitude.values.tolist(), ds.longitude.values.tolist()
        atlas = json.loads(ASSETS["/atlas.json"].read_text(encoding="utf-8"))
        return {"latitude": lat, "longitude": lon, "months": atlas["months"],
                "regions": {k: v["bounds"] for k, v in atlas["regions"].items()}}


@lru_cache(maxsize=8)
def monthly(index):
    with nc() as ds:
        stack = [ds[k].isel(time=index).to_numpy() for k in FIELDS]
    return np.stack([stack[0], stack[1], stack[0] - stack[1], stack[2]]).astype("<f4")


@lru_cache(maxsize=24)
def point(row, col):
    with nc() as ds:
        items = ds[FIELDS].isel(latitude=row, longitude=col).load()
    return {name: [float(v) if np.isfinite(v) else None for v in items[name].values] for name in FIELDS}


@lru_cache(maxsize=2)
def case(which):
    with np.load(ROOT / "results/case_maps.npz") as archive:
        return archive[which].astype("<f4").tobytes()


@lru_cache(maxsize=1)
def errors():
    with np.load(ROOT / "results/evaluation_map.npz") as archive:
        return archive["rmse"].astype("<f4").tobytes()


def cell_csv(index, month, region):
    meta = metadata()
    left, right, bottom, top = meta["regions"][region]
    model, observed, diff, coverage = monthly(index)
    out = io.StringIO()
    rows = csv.writer(out)
    rows.writerow(["month", "longitude", "latitude", "model_mg_m3", "satellite_mg_m3",
                   "model_minus_satellite_mg_m3", "satellite_cell_coverage",
                   "cell_area_km2", "used_for_metrics"])
    for j, y in enumerate(meta["latitude"]):
        if y < bottom or y > top or (y == top and top != 55):
            continue
        for i, x in enumerate(meta["longitude"]):
            if x < left or x > right or (x == right and right != 180):
                continue
            if np.isfinite(model[j, i]):
                dx = math.radians(min(x + .125, 180) - max(x - .125, 120))
                dy = math.sin(math.radians(min(y + .125, 55))) - math.sin(math.radians(max(y - .125, 20)))
                area = 6371**2 * dx * dy
                paired = np.isfinite(observed[j, i]) and coverage[j, i] >= .50
                rows.writerow([month, x, y, *[
                    f"{v:.7g}" if np.isfinite(v) else "" for v in
                    (model[j, i], observed[j, i], diff[j, i], coverage[j, i])
                ], f"{area:.8f}", int(paired)])
    return out.getvalue().encode("utf-8-sig")


class AtlasHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def output(self, payload, content_type, filename=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        if len(payload) > 1024 and "gzip" in self.headers.get("Accept-Encoding", ""):
            payload = gzip.compress(payload, compresslevel=3, mtime=0)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        url = urlsplit(self.path)
        params = parse_qs(url.query)
        try:
            if url.path in ASSETS:
                path = ASSETS[url.path]
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                if mime.startswith("text/") or mime in {"application/json", "application/javascript"}:
                    mime += "; charset=utf-8"
                self.output(path.read_bytes(), mime)
            elif url.path == "/api/meta":
                self.output(json.dumps(metadata()).encode(), "application/json")
            elif url.path in {"/api/map", "/api/export"}:
                month = params["month"][0]
                index = metadata()["months"].index(month)
                if url.path == "/api/map":
                    self.output(monthly(index).tobytes(), "application/octet-stream")
                else:
                    region = params.get("region", ["all"])[0]
                    self.output(cell_csv(index, month, region), "text/csv; charset=utf-8",
                                f"chlorophyll-{region}-{month}.csv")
            elif url.path == "/api/error":
                self.output(errors(), "application/octet-stream")
            elif url.path == "/api/case":
                which = params["case"][0]
                if which not in {"high", "low"}:
                    raise ValueError
                self.output(case(which), "application/octet-stream")
            elif url.path == "/api/cell":
                row, col = int(params["row"][0]), int(params["col"][0])
                meta = metadata()
                if not 0 <= row < len(meta["latitude"]) or not 0 <= col < len(meta["longitude"]):
                    raise ValueError
                self.output(json.dumps(point(row, col), allow_nan=False).encode(), "application/json")
            else:
                self.send_error(404)
        except (KeyError, ValueError, IndexError):
            self.send_error(400, "Invalid month, region or grid coordinates")
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    if not all(path.exists() for path in (SOURCE, ASSETS["/atlas.json"], ASSETS["/land.json"])):
        parser.error("Prepare the NetCDF and run analyse.py before starting the atlas")
    server = ThreadingHTTPServer((args.host, args.port), AtlasHandler)
    print(f"我方模型叶绿素图集 http://{args.host}:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
