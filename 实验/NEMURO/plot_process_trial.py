"""Plot the registered stations and the original site's seasonal cycle."""

import json
import sys

from run_process_trial import OUT, PROTOCOL
import matplotlib.pyplot as plt
import pandas as pd


ATLAS = PROTOCOL.parents[1] / "PISCES" / "历史图集"
sys.path.extend([str(ATLAS), str(ATLAS / ".deps")])
from figures import configure, decorate, heading, make_paths


def main():
    configure()
    plan = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    data = pd.read_csv(OUT / "过程对照逐月数据.csv", parse_dates=["month"]).set_index("month")
    months = data.loc["2020":"2025"].dropna(subset=["satellite_chla"])
    cycle = months.groupby(months.index.month).mean()
    fig = plt.figure(figsize=(12.2, 5.3))
    heading(fig, "西北太平洋 NEMURO 过程对照",
            "120°–180°E，20°–55°N   |   T1 点季节循环为 2020–2025 年逐月多年均值")
    grid = fig.add_gridspec(1, 2, left=.07, right=.97, bottom=.21, top=.77, width_ratios=(1.05, 1), wspace=.23)
    map_ax = fig.add_subplot(grid[0])
    decorate(map_ax, make_paths())
    map_ax.set_title("12 个预先划定的代表格点", loc="left", pad=13, fontsize=11)
    markers = {
        "development": ("o", "#0b7774", "开发格点"),
        "spatial_test": ("s", "#a25b30", "空间留出格点"),
        "first": ("*", "#243d57", "已做过程对照的 T1"),
    }
    shown = set()
    for s in plan["sites"]:
        key = "first" if s["id"] == plan["first_experiment_site"] else s["role"]
        marker, color, label = markers[key]
        map_ax.scatter(s["lon"], s["lat"], marker=marker, c=color, edgecolors="#fff",
                       linewidth=.7, s=94 if key == "first" else 43, zorder=6,
                       label=label if key not in shown else None)
        shown.add(key)
        map_ax.annotate(s["id"], (s["lon"], s["lat"]), xytext=(6, 3), textcoords="offset points",
                        fontsize=8, zorder=7)
    map_ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.11), ncol=3, fontsize=8)

    ax = fig.add_subplot(grid[1])
    ax.set_title("T1 点叶绿素季节循环", loc="left", pad=13, fontsize=11)
    for field, display, color, ls, width in (
        ("satellite_chla", "卫星观测", "#263b4a", "-", 2.6),
        ("default_chlorophyll", "默认", "#758c92", "--", 1.8),
        ("profile_entrainment_chlorophyll", "只改卷入补给", "#0c8279", "-", 1.9),
        ("diel_light_chlorophyll", "只改日内光照", "#b66c38", ":", 2.1),
        ("combined_chlorophyll", "两项都改", "#51689b", "-.", 1.8),
    ):
        ax.plot(cycle.index, cycle[field], color=color, linestyle=ls, linewidth=width, label=display)
    ax.set(xticks=range(1, 13), xlim=(1, 12), ylim=(0, None), xlabel="月份", ylabel="叶绿素 a（mg/m³）")
    ax.axvline(4, color="#263b4a", linewidth=.7, alpha=.3)
    ax.grid(axis="y", color="#dce5e6", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, fontsize=8)
    fig.savefig(OUT / "NEMURO格点与季节循环.png", dpi=180, facecolor="#fff")
    plt.close(fig)


if __name__ == "__main__":
    main()
