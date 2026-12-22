"""Plot one-step gains from the four metric tests and subsequent direction replay."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BG = "#0e1a29"
PANEL = "#172b40"
WHITE = "#f0f6ff"
MUTED = "#b2c5db"
GRAY = "#adc5dc"
GREEN = "#57e8bd"
BLUE = "#87bfff"
LINE = "#314961"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def draw(root, out):
    main = {r["method"]: r for r in read(root / "summary.csv") if r["graph"] == "full"}
    trial = [r for r in read(root / "direction.csv") if r["graph"] == "full"]
    ctx = {r["method"]: r for r in trial if r["family"] == "equal_family"}
    families = {r["family"] for r in trial if r["family"] != "equal_family"}
    stress = {(int(r["AT"]), r["method"]): r for r in read(root / "stress.csv")}
    amps = sorted({a for a, m in stress}, reverse=True)
    starts = int(main["raw"]["n"])
    if not (len(amps) == 3 and int(ctx["patch_B"]["n"]) == starts and
            abs(float(main["raw"]["macro_N"]) - float(ctx["raw"]["gain_N"])) < 1e-10):
        raise ValueError("Inconsistent comparison sets")
    baseline = float(main["raw"]["macro_N"])
    score = float(ctx["patch_B"]["gain_N"])
    delta = score - baseline
    item = [("Linear baseline", baseline, GRAY),
            ("JEPA distance", float(main["jepa"]["macro_N"]), BLUE),
            ("Field distance", float(main["field"]["macro_N"]), BLUE),
            ("Field + force distance", float(main["joint"]["macro_N"]), BLUE),
            ("Local iron + field", score, GREEN)]
    limit = 1.03 * max(v for _, v, _ in item)
    width, height = 8, 11.2
    fig = plt.figure(figsize=(width, height), dpi=162, facecolor=BG)
    def txt(x, y, msg, size=13, c=WHITE, bold=False, ha="left"):
        fig.text(x, y, msg, color=c, size=size, family="DejaVu Sans",
                 ha=ha, va="center", weight="bold" if bold else "normal")
    def box(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure,
                                 edgecolor="none", facecolor=color, zorder=0))
    txt(.05,.964,"EXPERIMENT 11     /     C-CORE     /     ARCHIVED FEMM DATA",11.4,MUTED,True)
    txt(.05,.908,"Which edit increases force?",24,WHITE,True)
    txt(.05,.857,f"{starts} starts at 625 AT. Each of the {len(families)} held-out families",14,MUTED)
    txt(.05,.828,"gets equal weight. Values show mean gain per decision.",14,MUTED)
    txt(.05,.773,"DISTANCE COMPARISON",11.8,BLUE,True)
    txt(.95,.773,"GAIN (N)",11.8,MUTED,True,"right")
    for i,(label,value,color) in enumerate(item):
        y = .728-i*.048 if i<4 else .475
        if i==4:
            box(.034,.371,.932,.17,PANEL)
            txt(.05,.514,"EXPLORATORY DIRECTION MODEL",11.8,GREEN,True)
        txt(.05,y,label,13.6,WHITE,i==4)
        box(.464,y-.010,.32,.020,LINE)
        box(.464,y-.010,.32*value/limit,.020,color)
        txt(.95,y,f"{value:+.3f}",14.5,color,True,"right")
    txt(.05,.429,"Using the starting layout’s measured magnetic field",13.4,MUTED)
    txt(.05,.399,f"and nearby iron added {delta:.3f} N over the linear baseline.",13.4,MUTED)
    txt(.05,.321,"Separate test across excitations",19,WHITE,True)
    txt(.05,.279,"One 625 AT fit per method. Starts are weighted equally.",12.8,MUTED)
    txt(.05,.227,"Input",12,MUTED,True)
    txt(.406,.227,"Starts",12,MUTED,True,"right")
    txt(.666,.227,"Linear",12,GRAY,True,"right")
    txt(.95,.227,"Iron + field",12,GREEN,True,"right")
    for i,amp in enumerate(amps):
        row = stress[amp,"raw"]
        other = stress[amp,"patch_B"]
        if row["starts"] != other["starts"]:
            raise ValueError("Mismatched stress-test starts")
        y=.18-i*.052
        box(.05,y+.026,.9,.001,LINE)
        txt(.05,y,f"{amp} AT",14,WHITE,True)
        txt(.406,y,row["starts"],14,MUTED,False,"right")
        for x,data,c in [(.666,row,GRAY),(.95,other,GREEN)]:
            msg=f"{float(data['mean_N']):+.3f} N".replace("-","−")
            txt(x,y,msg,14.2,c,True,"right")
    txt(.05,.025,"All comparisons replay existing solves. Candidate layouts vary by pool.",10.8,MUTED)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.results, args.out)
