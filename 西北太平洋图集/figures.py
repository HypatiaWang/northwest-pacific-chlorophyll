"""Export report figures with the same data, masks and colors as the atlas."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.path import Path as PlotPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import xarray as xr

from analyse import ASSETS, RESULTS, SOURCE


OUT = RESULTS / "图件"
INK, SOFT, MODEL, OBS = "#203944", "#536c73", "#28536f", "#08796c"
CHL = LinearSegmentedColormap.from_list("chl", ["#e7f6d5", "#b7dfa4", "#72b89c", "#2e8f85", "#1a597b", "#14355d"])
SIGNED = LinearSegmentedColormap.from_list("signed", ["#205483", "#70a7cc", "#f4f4e7", "#df9a73", "#983d2c"])
ERROR = LinearSegmentedColormap.from_list("rmse", ["#eef7f4", "#add5ce", "#5d9b9c", "#396d84", "#354965"])
COVERAGE = LinearSegmentedColormap.from_list("coverage", ["#efe9d8", "#d8e5d2", "#a1c1ae", "#5c9280", "#286768"])
LAND, WATER = "#d8ded9", "#edf1f2"
REGION_COLORS = {"west": "#63504d", "subtropical": "#276d77", "transition": "#926547", "north": "#3f6583"}


def configure():
    windows = Path("C:/Windows/Fonts/msyh.ttc")
    if windows.exists():
        fontManager.addfont(windows)
        plt.rcParams["font.family"] = FontProperties(fname=windows).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.labelcolor": INK,
                         "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
                         "axes.titlecolor": INK, "font.size": 10})


def make_paths():
    data = json.loads((ASSETS / "land.json").read_text(encoding="utf-8"))
    paths = []
    for polygon in data:
        rings = []
        for ring in polygon:
            codes = [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(ring) - 2) + [PlotPath.CLOSEPOLY]
            rings.append(PlotPath(ring, codes))
        paths.append(PlotPath.make_compound_path(*rings))
    return paths


def decorate(ax, paths, size=8):
    ax.set_facecolor(WATER)
    ax.set(xlim=(120, 180), ylim=(20, 55), aspect=1 / np.cos(np.deg2rad(37.5)))
    ax.set_xticks([120, 130, 140, 150, 160, 170, 180])
    ax.set_yticks([20, 30, 40, 50, 55])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°N"))
    ax.tick_params(labelsize=size, width=.5, length=3)
    ax.grid(color="#597a80", linestyle=":", linewidth=.55, alpha=.46, zorder=3)
    ax.set_axisbelow(False)
    for path in paths:
        ax.add_patch(PathPatch(path, facecolor=LAND, edgecolor="#536d71", lw=.55, zorder=4))
    for spine in ax.spines.values():
        spine.set_color("#788e91")
        spine.set_linewidth(.6)


def names(ax, seabasin=True):
    for text, lon, lat in [("日本海", 135, 43.8), ("鄂霍次克海", 151.8, 52.7),
                           ("西北太平洋", 165, 25)]:
        if not seabasin and text == "西北太平洋":
            continue
        ax.text(lon, lat, text, ha="center", va="center", color="#274b53", fontsize=8,
                bbox=dict(fc="#f7faf8", ec="none", alpha=.76, pad=1.4), zorder=6)


def outline(ax, bounds, color="#385c66"):
    left, right, bottom, top = bounds
    ax.add_patch(Rectangle((left, bottom), right-left, top-bottom, fill=False,
                           ec=color, lw=1.3, ls=(0, (4, 2)), zorder=5))


def heading(fig, title, subtitle):
    fig.text(.06, .945, title, ha="left", va="top", fontsize=19, weight="bold")
    fig.text(.06, .888, subtitle, ha="left", va="top", color=SOFT, fontsize=9.5)


def caption(fig, text):
    fig.text(.06, .05, text, ha="left", va="bottom", color=SOFT, fontsize=8)


def colorbar(fig, mesh, box, label, ticks):
    bar = fig.colorbar(mesh, cax=fig.add_axes(box), orientation="horizontal", ticks=ticks,
                       format=FuncFormatter(lambda value, _: f"{value:g}"))
    bar.minorticks_off()
    bar.outline.set_linewidth(.45)
    bar.ax.tick_params(labelsize=8, length=3)
    bar.ax.set_xlabel(label, fontsize=8, labelpad=2)


def save(fig, name):
    fig.savefig(OUT / name, dpi=190, facecolor="#fff")
    plt.close(fig)


def paired(lon, lat, paths):
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        sample = ds.sel(time="2019-04-01")
        model = sample.pisces_chla.where(sample.ocean).values
        satellite = sample.satellite_chla.where(sample.ocean).values
    fig = plt.figure(figsize=(13.6, 5.0))
    heading(fig, "2019 年 4 月西北太平洋表层叶绿素",
            "同月同网格比较 · 经纬网投影 · 0.25° 评价网格")
    grid = fig.add_gridspec(1, 3, left=.058, right=.974, bottom=.245, top=.79, wspace=.17)
    meshes = []
    for i, (field, title) in enumerate(zip([model, satellite, model-satellite],
                                             ["PISCES 回报", "GlobColour 卫星", "回报减观测"])):
        ax = fig.add_subplot(grid[0, i])
        decorate(ax, paths)
        options = dict(cmap=CHL, norm=LogNorm(.05, 4)) if i < 2 else dict(
            cmap=SIGNED, norm=TwoSlopeNorm(0, vmin=-2, vmax=2))
        meshes.append(ax.pcolormesh(lon, lat, field, shading="auto", zorder=1, **options))
        names(ax)
        ax.set_title(title, loc="left", fontsize=11, pad=8)
    colorbar(fig, meshes[0], [.12, .175, .42, .021], "叶绿素 a (mg/m³)", [.05, .2, 1, 4])
    colorbar(fig, meshes[2], [.703, .175, .235, .021], "差值 (mg/m³)", [-2, -1, 0, 1, 2])
    caption(fig, "灰绿色为陆地，浅灰为缺测。回报和观测共用对数色标。数据 CMEMS PISCES / GlobColour，海岸线 Natural Earth 1:50m。")
    save(fig, "01_月度回报与观测.png")


def seasonal(atlas, paths):
    fig = plt.figure(figsize=(13.3, 7.0))
    heading(fig, "西北太平洋四个统计区的季节循环",
            "1998–2014 年气候态 · 成对格点面积加权 · 图中纵轴随分区变化")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.13, 1.8], left=.057, right=.97,
                             bottom=.14, top=.80, wspace=.19)
    ax = fig.add_subplot(outer[0])
    decorate(ax, paths, 7)
    locations = {"west": (127.4, 38.7), "subtropical": (157.5, 25),
                 "transition": (157.5, 36), "north": (157.5, 48.2)}
    for key, (x, y) in locations.items():
        region = atlas["regions"][key]
        left, right, bottom, top = region["bounds"]
        ax.add_patch(Rectangle((left, bottom), right-left, top-bottom,
                               fc=REGION_COLORS[key], ec="none", alpha=.14, zorder=2))
        outline(ax, region["bounds"], REGION_COLORS[key])
        ax.text(x, y, region["name"], color=REGION_COLORS[key], va="center", ha="center",
                fontsize=9, weight="bold", bbox=dict(fc="#fff", ec="none", alpha=.8, pad=2), zorder=6)
    ax.set_title("固定经纬度统计区", loc="left", fontsize=11, pad=9)
    grid = outer[1].subgridspec(2, 2, wspace=.28, hspace=.48)
    legend = None
    for i, key in enumerate(locations):
        region = atlas["regions"][key]
        axis = fig.add_subplot(grid[i // 2, i % 2])
        cycle = region["cycle"]
        legend = [
            axis.plot([v["month"] for v in cycle], [v["pisces"] for v in cycle], color=MODEL,
                      ls="--", lw=1.8, label="PISCES 回报")[0],
            axis.plot([v["month"] for v in cycle], [v["satellite"] for v in cycle], color=OBS,
                      lw=1.9, marker="o", ms=2.5, label="卫星观测")[0],
        ]
        axis.set(xticks=[1, 4, 7, 10, 12], xlim=(1, 12))
        axis.set_title(region["name"], color=REGION_COLORS[key], loc="left", fontsize=10)
        axis.grid(axis="y", color="#dbe4e5", lw=.6)
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        if i % 2 == 0:
            axis.set_ylabel("mg/m³", fontsize=8)
        if i >= 2:
            axis.set_xlabel("月份", fontsize=8)
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.69, .091), ncol=2, frameon=False, fontsize=9)
    caption(fig, "西缘带包含矩形框内的近岸和边缘海。每个目标格点的卫星有效面积至少为 50%。海岸线 Natural Earth 1:50m。")
    save(fig, "02_分区季节循环.png")


def spatial(lon, lat, paths):
    with np.load(RESULTS / "evaluation_map.npz") as values:
        fields = [values["rmse"], np.where(values["n"] > 0, values["n"], np.nan)]
    fig = plt.figure(figsize=(11.8, 5.7))
    heading(fig, "回报误差的空间分布与配对月份数",
            "1997 年 9 月至 2025 年 12 月 · 目标格点卫星有效面积至少为 50%")
    grid = fig.add_gridspec(1, 2, left=.065, right=.968, bottom=.258, top=.79, wspace=.18)
    meshes = []
    for i, field in enumerate(fields):
        ax = fig.add_subplot(grid[0, i])
        decorate(ax, paths)
        meshes.append(ax.pcolormesh(lon, lat, field, cmap=ERROR if i == 0 else COVERAGE,
                                    vmin=0, vmax=1.5 if i == 0 else 340, zorder=1))
        names(ax)
        ax.set_title(["逐格点 RMSE", "逐格点有效配对月份"][i], loc="left", fontsize=11, pad=8)
    colorbar(fig, meshes[0], [.105, .185, .345, .022], "RMSE (mg/m³)", [0, .5, 1, 1.5])
    colorbar(fig, meshes[1], [.58, .185, .345, .022], "月份数", [0, 100, 200, 300, 340])
    caption(fig, "RMSE 色标上限为 1.5 mg/m³。每个格点按该点的实际配对月份计算。海岸线 Natural Earth 1:50m。")
    save(fig, "03_长期空间误差与覆盖.png")


def annual_cases(atlas, lon, lat, paths):
    fig = plt.figure(figsize=(13.2, 9))
    heading(fig, "中纬外海叶绿素异常年份",
            "相对 1998–2014 年同月气候态 · 虚线内为选年统计区 · 每个格点至少 9 个有效月")
    grid = fig.add_gridspec(2, 2, left=.08, right=.96, bottom=.15, top=.83, wspace=.14, hspace=.26)
    with np.load(RESULTS / "case_maps.npz") as maps:
        for r, key in enumerate(["high", "low"]):
            info = atlas["cases"][key]
            for c, layer in enumerate(maps[key]):
                ax = fig.add_subplot(grid[r, c])
                decorate(ax, paths)
                mesh = ax.pcolormesh(lon, lat, layer, cmap=SIGNED,
                                     norm=TwoSlopeNorm(0, vmin=-.5, vmax=.5), zorder=1)
                names(ax)
                outline(ax, atlas["regions"]["transition"]["bounds"])
                label = "卫星观测" if c == 0 else "PISCES 回报"
                anomaly = info["anomaly"] if c == 0 else info["model_anomaly"]
                ax.set_title(f"{info['year']} 年 {label}   区域均值 {anomaly:+.3f} mg/m³",
                             loc="left", fontsize=10, pad=8)
    colorbar(fig, mesh, [.285, .104, .44, .014], "叶绿素 a 年度距平 (mg/m³)", [-.5, -.25, 0, .25, .5])
    high, low = (atlas["cases"][label]["year"] for label in ("high", "low"))
    caption(fig, f"{high} 年和 {low} 年为 2002–2019 年中纬外海卫星年度距平的最高和最低年份。海岸线 Natural Earth 1:50m。")
    save(fig, "04_异常年份地理对比.png")


def annual_series(atlas):
    fig = plt.figure(figsize=(11.5, 5))
    heading(fig, "中纬外海叶绿素年度距平",
            "135°–180°E、30°–42°N · 相对 1998–2014 年气候态")
    axis = fig.add_axes([.085, .22, .87, .55])
    region = atlas["regions"]["transition"]
    rows = [v for v in region["annual"] if v["year"] >= 1998]
    axis.axhline(0, color="#86989a", lw=.85)
    for key, text, color, style in (("pisces_anomaly", "PISCES", MODEL, "--"),
                                    ("satellite_anomaly", "卫星", OBS, "-")):
        axis.plot([v["year"] for v in rows], [v[key] for v in rows], style, color=color,
                  marker="o", lw=1.7, ms=3.5, label=text)
    for info in atlas["cases"].values():
        axis.annotate(f"{info['year']}  {info['anomaly']:+.3f}", (info["year"], info["anomaly"]),
                      (0, 11 if info["anomaly"] > 0 else -18), textcoords="offset points",
                      ha="center", color=OBS, fontsize=9, weight="bold")
    axis.set(ylabel="叶绿素 a 距平 (mg/m³)", xlabel="年份",
             xticks=[1998, 2002, 2006, 2010, 2014, 2019, 2025])
    axis.grid(axis="y", color="#dbe4e5", lw=.7)
    axis.margins(y=.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right")
    caption(fig, "每年须包含 12 个有效月，每月有效配对海洋格点覆盖该区域至少 50% 面积。回报和卫星分别减去各自的气候态。")
    save(fig, "05_中纬外海年度距平.png")


def environment_cases(atlas):
    fig = plt.figure(figsize=(12, 10))
    heading(fig, "两个异常年份的环境变化",
            "中纬外海 · 135°–180°E / 30°–42°N · 虚线标出各案例叶绿素距平最高或最低的月份")
    grid = fig.add_gridspec(6, 2, left=.2, right=.96, top=.806, bottom=.125, wspace=.18, hspace=.18)
    keys = ["satellite_anomaly", "sst", "mld", "sla", "no3", "par"]
    for i, key in enumerate(keys):
        label, unit = atlas["drivers"].get(key, ("卫星叶绿素", "mg/m³"))
        extent = max(abs(point[key]) for case in atlas["cases"].values() for point in case["monthly"])
        for j, case in enumerate(atlas["cases"].values()):
            axis = fig.add_subplot(grid[i, j])
            series = [point[key] for point in case["monthly"]]
            axis.axhline(0, lw=.65, color="#a6b7b7")
            axis.axvline(int(case["peak_month"][5:7]), lw=.9, ls=":", color="#a77145")
            axis.plot(range(1, 13), series, marker="o", ms=2.2, lw=1.45,
                      color=OBS if i == 0 else MODEL)
            axis.set(xlim=(.72, 12.3), ylim=(-extent*1.13, extent*1.13),
                     yticks=[-extent, 0, extent], xticks=[1, 3, 6, 9, 12])
            axis.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.2g}"))
            axis.tick_params(labelsize=7, length=2, labelbottom=i == len(keys) - 1)
            axis.spines[["top", "right"]].set_visible(False)
            if i == 0:
                axis.set_title(f"{case['year']} 年", loc="left", fontsize=11, pad=8)
            if j == 0:
                axis.set_ylabel(f"{label}\n({unit})", fontsize=8, rotation=0,
                                ha="right", va="center", labelpad=13)
            if i == len(keys) - 1:
                axis.set_xlabel("月份", fontsize=8)
    caption(fig, "叶绿素参考期 1998–2014 年，环境变量参考期 2002–2014 年。原始观测及再分析来源见分析说明。")
    save(fig, "06_异常年份环境变量.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    configure()
    atlas_data = json.loads((RESULTS / "atlas.json").read_text(encoding="utf-8"))
    land = make_paths()
    with xr.open_dataset(SOURCE, engine="h5netcdf") as ds:
        longitude, latitude = ds.longitude.values, ds.latitude.values
    paired(longitude, latitude, land)
    seasonal(atlas_data, land)
    spatial(longitude, latitude, land)
    annual_cases(atlas_data, longitude, latitude, land)
    annual_series(atlas_data)
    environment_cases(atlas_data)
    print("Exported", len(list(OUT.glob("*.png"))), "figures")
