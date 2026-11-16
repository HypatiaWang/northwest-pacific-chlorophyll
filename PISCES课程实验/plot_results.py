"""Generate report plots from the calibrated holdout data and actual score tables."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from run_experiment import RESULTS, ROOT, xr

ATLAS = ROOT.parent / "西北太平洋图集"
sys.path.insert(0, str(ATLAS / ".deps"))
sys.path.insert(0, str(ATLAS))
from figures import SIGNED, configure, decorate, make_paths, names


FIGURES = ROOT / "图件"
PALETTE = {"obs": "#212e39", "P0": "#a26b45", "P1": "#8a9a8b", "P2": "#4d7798", "P3": "#176f68"}
LABELS = {"obs": "卫星 Chl-a", "P0": "原始 PISCES", "P1": "季节修正", "P2": "岭回归", "P3": "梯度提升树"}
STYLES = {"obs": "solid", "P0": (0, (4, 2)), "P1": "dotted", "P3": "solid"}


def holdout_maps():
    with xr.open_dataset(RESULTS / "留出期配对回报.nc", engine="h5netcdf") as ds:
        loc = ds.sel(time="2022-04-01")
        base = (loc.P0 - loc.obs).values
        tree = (loc.P3 - loc.obs).values
        longitude, latitude = ds.longitude.values, ds.latitude.values
    fig = plt.figure(figsize=(10.6, 3.75), facecolor="white")
    grid = fig.add_gridspec(1, 3, left=.054, right=.983, bottom=.25, top=.87, wspace=.22)
    paths = make_paths()
    for i, (values, title) in enumerate(zip(
        [base, tree, np.abs(base) - np.abs(tree)],
        ["原始 PISCES 偏差", "梯度提升树修正后偏差", "绝对误差减少量"]
    )):
        axis = fig.add_subplot(grid[0, i])
        decorate(axis, paths, 6.6)
        mesh = axis.pcolormesh(longitude, latitude, values,
                               cmap=SIGNED, norm=TwoSlopeNorm(0, vmin=-1.5, vmax=1.5),
                               shading="auto", zorder=1)
        names(axis)
        axis.set_title(title, fontsize=9, loc="left", pad=7)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.21, .162, .58, .025]),
                       orientation="horizontal", ticks=[-1.5, -1, 0, 1, 1.5], extend="both")
    bar.outline.set_linewidth(.6)
    bar.ax.tick_params(labelsize=7, length=2)
    bar.set_label("mg/m³", size=7)
    fig.savefig(FIGURES / "测试期代表月份空间对照.png", dpi=235)
    plt.close(fig)


def holdout_cycles():
    cycle = pd.read_csv(RESULTS / "季节循环.csv").query("stage == 'test'")
    annual = pd.read_csv(RESULTS / "测试期年际距平.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.35), gridspec_kw={"wspace": .30}, facecolor="white")
    for key in ("obs", "P0", "P1", "P3"):
        data = cycle[(cycle.region == "中纬外海") & (cycle.model == key)].sort_values("month")
        axes[0].plot(data.month, data.chla, color=PALETTE[key], linestyle=STYLES[key],
                     linewidth=2 if key in {"obs", "P3"} else 1.55, label=LABELS[key])
        data = annual[(annual.region == "中纬外海") & (annual.model == key)].sort_values("year")
        axes[1].plot(data.year, data.anomaly, color=PALETTE[key], linestyle=STYLES[key],
                     linewidth=2 if key in {"obs", "P3"} else 1.55, marker="o", markersize=3)
    axes[0].set(xlabel="月份", ylabel="叶绿素 a (mg/m³)", xticks=[1, 3, 5, 7, 9, 11])
    axes[1].set(xlabel="年份", ylabel="年度距平 (mg/m³)", xticks=np.arange(2020, 2026))
    axes[0].set_title("中纬外海季节循环", loc="left", fontsize=10)
    axes[1].set_title("中纬外海年际距平", loc="left", fontsize=10)
    axes[1].axhline(0, color="#9eaeb4", linewidth=.7)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#d9e2e4", linewidth=.7)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=4, fontsize=8, bbox_to_anchor=(.515, .01))
    fig.subplots_adjust(bottom=.26, top=.88, left=.09, right=.975)
    fig.savefig(FIGURES / "中纬外海季节与年际变化.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    configure()
    holdout_maps()
    holdout_cycles()
