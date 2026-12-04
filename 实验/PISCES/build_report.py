"""Build the course report using the frozen experiment outputs."""

import csv
import json
import math
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "图件"
REPORT = ROOT.parents[1] / "文档" / "西北太平洋叶绿素回报校准实验报告.docx"
INK = RGBColor(0, 0, 0)
MUTED = RGBColor.from_string("40505A")
BODY = "宋体"
DISPLAY = "微软雅黑"


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def east_asia(style, name):
    style.font.name = name
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)


def configure(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(2.05), Cm(2.05)
    sec.top_margin, sec.bottom_margin = Cm(1.85), Cm(1.75)
    for name, face, size, bold in (
        ("Normal", BODY, 10.8, False),
        ("Title", DISPLAY, 23, True),
        ("Subtitle", DISPLAY, 11, False),
        ("Heading 1", DISPLAY, 14, True),
        ("Heading 2", DISPLAY, 12, True),
        ("Caption", BODY, 9.2, False),
    ):
        style = doc.styles[name]
        east_asia(style, face)
        style.font.size, style.font.bold = Pt(size), bold
        style.font.italic = False
        style.font.color.rgb = INK
        fmt = style.paragraph_format
        fmt.line_spacing = 1.20
        fmt.space_after = Pt(6)
        fmt.space_before = Pt(9 if name.startswith("Heading") else 0)
        fmt.keep_with_next = name in {"Title", "Subtitle", "Heading 1", "Heading 2"}
    doc.styles["Title"].paragraph_format.space_after = Pt(7)
    doc.styles["Subtitle"].paragraph_format.space_after = Pt(14)
    doc.styles["Caption"].font.color.rgb = MUTED
    for name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
        props = doc.styles[name].element.get_or_add_pPr()
        border = props.find(qn("w:pBdr"))
        if border is not None:
            props.remove(border)
    doc.core_properties.title = "西北太平洋叶绿素回报校准实验报告"
    doc.core_properties.subject = "PISCES 叶绿素月回报与梯度提升树校准的时间留出评价"
    doc.core_properties.author = ""
    doc.core_properties.keywords = "PISCES, GlobColour, Chl-a, 梯度提升树, 时间留出"


def paragraph(doc, text):
    return doc.add_paragraph(text)


def heading(doc, text):
    doc.add_heading(text, level=1)


def caption(doc, text):
    p = doc.add_paragraph(text, style="Caption")
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    return p


def table(doc, headers, values, widths):
    obj = doc.add_table(rows=1, cols=len(headers))
    obj.autofit = False
    for column, width in zip(obj.columns, widths):
        column.width = Cm(width)
    properties = obj._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        line = OxmlElement(f"w:{edge}")
        for key, val in {"val": "single", "sz": "4", "color": "D9D9D9"}.items():
            line.set(qn(f"w:{key}"), val)
        borders.append(line)
    properties.append(borders)
    margin = OxmlElement("w:tblCellMar")
    for edge, size in (("top", "70"), ("bottom", "70"), ("left", "115"), ("right", "115")):
        child = OxmlElement(f"w:{edge}")
        child.set(qn("w:w"), size)
        child.set(qn("w:type"), "dxa")
        margin.append(child)
    properties.append(margin)
    obj.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for idx, items in enumerate([headers, *values]):
        row = obj.rows[0] if idx == 0 else obj.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, (cell, label, width) in enumerate(zip(row.cells, items, widths)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(label))
            r.font.size = Pt(9.7)
            r.bold = idx == 0
            if idx == 0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "E2EDF2")
                cell._tc.get_or_add_tcPr().append(fill)
    return obj


def figure(doc, file, width, alt, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(FIGURES / file), width=Cm(width))
    shape._inline.docPr.set("descr", alt)
    caption(doc, text)


def link(paragraph, title, url):
    rel = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link_element = OxmlElement("w:hyperlink")
    link_element.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "28536F")
    props.append(color)
    run.append(props)
    text = OxmlElement("w:t")
    text.text = title
    run.append(text)
    link_element.append(run)
    paragraph._p.append(link_element)


def fmt(value):
    return f"{float(value):.3f}"


def percentage(before, after):
    return 100 * (float(before) - float(after)) / float(before)


def main():
    scores = read_csv("误差汇总.csv")
    tests = {(r["region"], r["model"]): r for r in scores if r["stage"] == "test"}
    val = {(r["region"], r["model"]): r for r in scores if r["stage"] == "validation"}
    run = read_json("运行结果.json")
    parameters = run["tree"]
    audit = read_json("独立结果复核.json")
    overall = lambda key: tests[("全区", key)]["rmse"]
    improvement = percentage(overall("P0"), overall("P3"))
    seasonal = read_csv("季节循环.csv")
    annual = read_csv("测试期年际距平.csv")

    def cycle(region, key):
        values = [float(row["chla"]) for row in seasonal
                  if row["stage"] == "test" and row["region"] == region and row["model"] == key]
        return values.index(max(values)) + 1, max(values) - min(values)

    def anomaly_rmse(region, model):
        series = {r["year"]: float(r["anomaly"]) for r in annual
                  if r["region"] == region and r["model"] == model and r["anomaly"]}
        obs = {r["year"]: float(r["anomaly"]) for r in annual
               if r["region"] == region and r["model"] == "obs" and r["anomaly"]}
        years = series.keys() & obs.keys()
        return math.sqrt(sum((series[y] - obs[y]) ** 2 for y in years) / len(years))

    doc = Document()
    configure(doc)
    doc.add_paragraph("西北太平洋叶绿素回报校准实验报告", style="Title")
    doc.add_paragraph("大数据分析实践课程实验", style="Subtitle")
    p = paragraph(doc, "")
    p.add_run("实验结果  ").bold = True
    p.add_run(f"在 2020–2025 年的 {run['n_test']:,} 条共同配对样本上，梯度提升树校准将面积加权 RMSE "
              f"从 {fmt(overall('P0'))} 降至 {fmt(overall('P3'))} mg/m³，降幅 {improvement:.1f}%。"
              "这项改善主要表现在月度格点误差。")
    heading(doc, "一 实验任务与数据")
    paragraph(doc, "任务是用历史环境资料还原西北太平洋的月平均表层叶绿素，并用同月卫星叶绿素评价原始回报和新模型。"
              "研究区为 120°E–180°、20°N–55°N，使用 0.25° 月网格。原始回报来自 CMEMS PISCES，"
              "观测参照为 GlobColour，环境输入包括近表层水温、混合层深度、SLA、三种营养盐和 PAR。")
    caption(doc, "表 1　时间划分与有效格点月样本")
    table(doc, ["用途", "年份", "月份数", "共同样本数"],
          [("率定", "2002–2014", "156", f"{run['n_train_common']:,}"),
           ("选参数", "2015–2019", "60", f"{run['n_validation']:,}"),
           ("时间留出测试", "2020–2025", "72", f"{run['n_test']:,}")], [4.8, 4.4, 3.5, 4.2])
    p = paragraph(doc, "各模型在同一批样本上评分。保留回报与观测浓度均为正、"
              "卫星有效面积至少占目标格点 50% 且环境变量完整的海洋格点。"
              "从 2002 年开始建模，使三个阶段采用 NASA POWER 的同一 PAR 来源时期。")
    p.paragraph_format.space_before = Pt(7)
    heading(doc, "二 模型思路")
    paragraph(doc, "以 PISCES 估计为起点，用率定期卫星观测学习它的偏差。"
              "先对浓度加 0.0001 mg/m³ 后取自然对数，用卫星与 PISCES 的对数差作为修正目标。"
              "P1 学习四个统计区各月的面积加权平均偏差。P2 和 P3 分别用岭回归和梯度提升树，"
              "在 P1 的基础上学习剩余偏差。")
    paragraph(doc, "两种学习模型都使用原始回报、经纬度、月份的周期编码和相同环境变量。"
              "梯度提升树顺次拟合前一轮还没解释的残差。将两部分修正加回原始对数浓度，"
              "再反变换为 mg/m³，并将可能出现的微小负值截为零。")
    heading(doc, "三 评价指标")
    paragraph(doc, "误差取回报减卫星观测。RMSE 为格点面积加权均方误差的平方根，因此对少量大误差更敏感。"
              "MAE 为面积加权绝对误差，平均偏差的正负表示回报总体偏高或偏低。"
              "三个指标都在同一批格点和月份上计算，单位为 mg/m³。")
    paragraph(doc, "季节振幅取 12 个月气候态的最大值减最小值。年度距平先去掉率定期的同格点同月气候态，"
              "再汇总 12 个有效月。评价结果按全区、西缘带、副热带外海、中纬外海和北部外海统计。")

    doc.add_page_break()
    heading(doc, "四 调参设置与留出结果")
    paragraph(doc, f"率定期每月每区分层抽样，P2 与 P3 共用 {run['n_fit_sample']:,} 条训练样本，"
              "按各层代表的海洋面积重新加权。岭回归搜索 4 个 α，梯度提升树比较 8 组组合，"
              "搜索迭代轮数 100 或 200、叶节点上限 15 或 31、L2 正则 0 或 1。"
              f"学习率固定为 0.07，最小叶样本数为 35。验证期 RMSE 选出 α={run['ridge_alpha']}，"
              f"以及 {parameters['max_iter']} 轮、{parameters['max_leaf_nodes']} 个叶节点上限、"
              f"L2={parameters['l2_regularization']} 的树模型。选定配置保存后，脚本再读取测试期卫星浓度。")
    caption(doc, "表 2　全区校准效果  单位 mg/m³")
    model_labels = [("P0", "原始 PISCES"), ("P1", "季节修正"), ("P2", "季节修正加岭回归"),
                    ("P3", "季节修正加梯度提升树")]
    table(doc, ["模型", "验证 RMSE", "测试 RMSE", "测试 MAE", "测试平均偏差"], [
        (label, fmt(val[("全区", key)]["rmse"]), fmt(tests[("全区", key)]["rmse"]),
         fmt(tests[("全区", key)]["mae"]), fmt(tests[("全区", key)]["bias"]))
        for key, label in model_labels
    ], [5.3, 2.9, 2.9, 2.7, 3.1])
    p = paragraph(doc, f"树模型在六个测试年逐年均降低了空间 RMSE。四个统计区的合并结果也都改善，"
                  "其中西缘带的绝对降幅最大，RMSE 从 "
                  f"{fmt(tests[('西缘带', 'P0')]['rmse'])} 降至 {fmt(tests[('西缘带', 'P3')]['rmse'])} mg/m³。")
    p.paragraph_format.space_before = Pt(7)
    caption(doc, "表 3　各统计区留出期 RMSE  单位 mg/m³")
    table(doc, ["统计区", "原始 PISCES", "季节修正", "梯度提升树", "较原始降幅"], [
        (region, fmt(tests[(region, "P0")]["rmse"]), fmt(tests[(region, "P1")]["rmse"]),
         fmt(tests[(region, "P3")]["rmse"]),
         f"{percentage(tests[(region, 'P0')]['rmse'], tests[(region, 'P3')]['rmse']):.1f}%")
        for region in ("西缘带", "副热带外海", "中纬外海", "北部外海")
    ], [4.5, 3.1, 3.0, 3.3, 3.0])
    figure(doc, "测试期代表月份空间对照.png", 16.8,
           "2022年4月西北太平洋三联地图。比较原始和树模型误差，第三图显示绝对误差减少量。",
           "图 1　2022 年 4 月的留出期样例。前两图为回报减观测，右图正值表示绝对误差减小。"
           "海岸线为 Natural Earth 1:50m。")

    doc.add_page_break()
    heading(doc, "五 季节变化与年际变化")
    _, mid_obs = cycle("中纬外海", "obs")
    _, mid_0 = cycle("中纬外海", "P0")
    _, mid_3 = cycle("中纬外海", "P3")
    north_obs, _ = cycle("北部外海", "obs")
    north_model, _ = cycle("北部外海", "P3")
    paragraph(doc, f"中纬外海的卫星、原始回报与树模型都在 4 月达到峰值。"
              f"季节振幅由 {mid_0:.3f} 降到 {mid_3:.3f} mg/m³，卫星为 {mid_obs:.3f} mg/m³。"
              f"北部外海卫星峰值为 {north_obs} 月，树模型峰值落到 {north_model} 月。"
              "这说明降低全时段误差后，仍需单独检查季节时序。")
    figure(doc, "中纬外海季节与年际变化.png", 16.3,
           "中纬外海四套方法的季节循环与2020至2025年年度距平对比折线图。",
           "图 2　季节曲线为 2020–2025 年各月平均。年度距平使用 2002–2014 年同格点同月气候态。")
    paragraph(doc, f"中纬外海六年年度距平 RMSE 为原始回报 {anomaly_rmse('中纬外海', 'P0'):.4f}、"
              f"树模型 {anomaly_rmse('中纬外海', 'P3'):.4f} mg/m³。"
              "月度格点误差下降后，这里的年际异常误差基本持平。六个年度值主要用于比较逐年方向和幅度。")
    heading(doc, "六 变量对照与极端误差")
    paragraph(doc, f"固定树模型结构和超参数，移除混合层深度后重新训练，"
              f"全区测试 RMSE 从 {float(overall('P3')):.4f} 升至 "
              f"{float(overall('P3_no_mld')):.4f} mg/m³。"
              "这个幅度表示该变量在这套校准中的额外信息。")
    tail = audit["ridge_extreme"]["values"]
    paragraph(doc, f"岭回归的 MAE 低于原始回报，但少数极端误差拉高了 RMSE。以 2022 年 6 月、137°E 和 54°N "
              f"的格点为例，卫星浓度为 {tail['obs']:.2f}，岭回归校准后为 {tail['P2']:.2f} mg/m³。"
              f"回查发现硅酸盐项对预测对数修正的贡献为 +{audit['ridge_extreme']['linear_terms']['si']:.2f}，"
              "指数反变换进一步放大了该点的预测值。")
    heading(doc, "七 结论与适用范围")
    paragraph(doc, f"同一批留出样本上，梯度提升树将全区 RMSE 降低 {improvement:.1f}%，"
              "适合用作西北太平洋历史条件下的回报校准候选。混合层深度的对照结果可用于下一轮变量筛选。"
              "后续评价仍须关注北部季节相位、异常年的幅度与极端格点。")
    p = doc.add_paragraph(style="Caption")
    p.add_run("数据与方法  ")
    link(p, "CMEMS PISCES", "https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_BGC_001_029/description")
    p.add_run(" / ")
    link(p, "GlobColour", "https://data.marine.copernicus.eu/product/OCEANCOLOUR_GLO_BGC_L4_MY_009_104/description")
    p.add_run(" / ")
    link(p, "NASA POWER PAR", "https://power.larc.nasa.gov/docs/methodology/data/derived/derived-parameters/")
    p.add_run(" / ")
    link(p, "scikit-learn 1.5 梯度提升树", "https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html")
    doc.save(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
