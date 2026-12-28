"""Draw the README pictures as SVG, each in a light and a dark version: `python scripts/draw_figures.py`.

Every result shown is read from docs/results/. The free drawings are credited in assets/drawings/README.md.
"""
import base64
import csv
import json
import math
from datetime import date
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", line="#c9ced4", ink="#1f2328", soft="#57606a", one="#0b7285", group="#7a4fb5", low="#2f8f4e", mid="#b07a00", bad="#b3261e", zone="#fdf0e3", on="#ffffff"),
    "dark": dict(bg="#0d1117", line="#3d444d", ink="#e6edf3", soft="#a5adb7", one="#3fb8cf", group="#b794f0", low="#56c47a", mid="#e3b341", bad="#ff8a80", zone="#2a1f14", on="#0d1117"),
}
EVAL = json.loads((ROOT / "docs/results/evaluation.json").read_text())
DAYS = list(csv.DictReader((ROOT / "docs/results/service_history.csv").open()))
PATIENTS = EVAL["data"]["patients"]
SERVICE, ONCE = float(DAYS[-1]["reported_cv_auc"]), EVAL["each_patient_once"]


class Art:
    def __init__(self, theme, w, h, title, desc):
        self.t, self.w, self.h, self.title, self.desc, self.parts = THEMES[theme], w, h, title, desc, []
        self.box(0, 0, w, h, self.t["bg"])

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=15, fill=None, weight=400, anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill or self.t["ink"]}">{escape(s)}</text>')

    def box(self, x, y, w, h, fill, stroke="none"):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def line(self, x1, y1, x2, y2, stroke=None, width=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke or self.t["soft"]}" stroke-width="{width}"{d}/>')

    def dot(self, x, y, r, fill, stroke=None):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke or self.t["bg"]}" stroke-width="2"/>')

    def arrow(self, *points, color=None):
        """An arrow through the points given as x, y, x, y, ..."""
        c, p = color or self.t["soft"], list(zip(points[::2], points[1::2]))
        (x1, y1), (x2, y2) = p[-2:]
        a = math.atan2(y2 - y1, x2 - x1)
        self.add(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in p[:-1] + [(x2 - 7 * math.cos(a), y2 - 7 * math.sin(a))])}" fill="none" stroke="{c}" stroke-width="1.8"/>')
        self.add(f'<polygon points="{" ".join(f"{x2 + dx * math.cos(a) - dy * math.sin(a):.1f},{y2 + dx * math.sin(a) + dy * math.cos(a):.1f}" for dx, dy in ((0, 0), (-11, 5.5), (-11, -5.5)))}" fill="{c}"/>')

    def drawing(self, x, y, w, h, file):
        kind = "png" if file.endswith("png") else "svg+xml"
        self.add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:image/{kind};base64,{base64.b64encode((OUT / "drawings" / file).read_bytes()).decode()}"/>')

    def step(self, x, y, n, head, sub, color=None):
        self.text(x, y, n, 22, color or self.t["one"], 700)
        self.text(x + 22, y, head, 18, weight=700)
        self.text(x + 22, y + 23, sub, 15, self.t["soft"])

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img" aria-labelledby="t d">\n'
                f'<title id="t">{escape(self.title)}</title>\n<desc id="d">{escape(self.desc)}</desc>\n' + "\n".join(self.parts) + "\n</svg>\n")


def outcomes(a, x, y, gap):
    for i, (color, word, when) in enumerate((("low", "Routine", "again in 3 years"), ("mid", "Early", "again in 12 months"), ("bad", "Refer now", "colposcopy"))):
        a.dot(x, y + i * gap, 11, a.t[color])
        a.text(x + 24, y + i * gap - 2, word, 17, weight=700)
        a.text(x + 24, y + i * gap + 18, when, 15, a.t["soft"])


def opening(theme):
    d = EVAL["data"]
    a = Art(theme, 880, 690, "From a screening visit to a question of trust",
            f"1, women attend screening. 2, answers become numbers. 3, two models look at each patient. 4, the more urgent view sets the recall. 5, the service has run on {len(DAYS)} days. "
            f"6, it reported a score of {SERVICE:.2f}, but {ONCE['auc']:.2f} when each patient counts once.")
    t = a.t
    X, Y = (12, 312, 612), (30, 380)
    for i, (h, s) in enumerate((("Women attend screening", f"{d['patients']} patients, {d['positive']} positive biopsies"), ("Answers become numbers", "32 facts about each patient"),
                                ("Two models take a look", "the patient, and the group"), ("One recommendation", "the more urgent view wins"),
                                ("It runs every day", f"{len(DAYS)} daily runs, none failed"), ("Can we trust the score?", "AUC: 0.5 is a coin toss"))):
        a.step(X[i % 3], Y[i // 3], str(i + 1), h, s)
    for y in (185, 525):
        a.arrow(274, y, 298, y)
        a.arrow(580, y, 604, y)
    a.line(12, 341, 868, 341, t["line"])

    a.drawing(62, 78, 164, 210, "visit.png")
    a.text(142, 314, "a few questions, an examination", 15, t["soft"], anchor="middle")

    a.drawing(330, 92, 104, 130, "report.svg")
    for i, s in enumerate(("age", "pregnancies", "smoking", "contraception", "infections")):
        a.text(452, 112 + i * 25, s, 15)
    a.text(441, 262, "Many answers are missing:", 15, anchor="middle")
    a.text(441, 283, f"{d['columns_with_gaps']} of 32 facts have gaps", 15, t["soft"], anchor="middle")

    a.drawing(630, 84, 100, 100, "network.svg")
    a.text(748, 118, "XGBoost", 17, t["one"], 700)
    a.text(748, 140, "How likely is", 15)
    a.text(748, 160, "a positive biopsy?", 15)
    for i, (x, y) in enumerate(((646, 232), (662, 222), (656, 246), (676, 238), (642, 254), (670, 258), (704, 266), (714, 280), (698, 284))):
        a.dot(x, y, 7, t["group"] if i < 6 else t["bg"], t["bg"] if i < 6 else t["group"])
    a.text(748, 238, "K-means", 17, t["group"], 700)
    a.text(748, 260, "Which group is", 15)
    a.text(748, 280, "this patient like?", 15)

    outcomes(a, 58, 462, 66)

    a.drawing(330, 440, 92, 120, "database.svg")
    for i, s in enumerate(("06:00 UTC", "15 rows arrive", "check for change", "retrain if needed")):
        a.text(438, 462 + i * 28, s, 15, weight=700 if i == 0 else 400)
    a.text(441, 612, "in Docker, on one server", 15, t["soft"], anchor="middle")

    def at(v):
        return 636 + (v - .5) / .5 * 214
    for y, name, v, color in ((474, "What the service reported", SERVICE, t["soft"]), (548, "Each patient counted once", ONCE["auc"], t["one"])):
        a.text(644, y - 18, name, 15, weight=600)
        a.line(at(.5), y, at(v), y, color, 3)
        a.dot(at(v), y, 8, color)
        a.text(at(v) + 15, y + 6, f"{v:.2f}", 18, weight=700)
    a.line(at(.5), 440, at(.5), 578)
    a.line(at(.5), 578, at(1), 578)
    for v in (.5, .75, 1):
        a.line(at(v), 578, at(v), 584)
        a.text(at(v), 601, f"{v:g}", 14, t["soft"], anchor="middle")
    a.text(740, 640, "Not yet: some patients", 17, t["bad"], 700, "middle")
    a.text(740, 661, "were counted twice.", 17, t["bad"], 700, "middle")
    return a.svg()


def workflow(theme):
    a = Art(theme, 880, 742, "How the pipeline works",
            "a, every day: 15 rows arrive, are stored, cleaned and turned into features, and the newest 105 patients are compared with the reference. If more than 15% of features changed, XGBoost is retrained; K-means is refitted "
            "every day. b, on request: the facts of one patient go to both models, and the more urgent of the two sets the recall.")
    t = a.t

    def node(x, y, head, lines, color=None, anchor="middle"):
        a.text(x, y, head, 17, color, 700, anchor)
        for i, s in enumerate(lines):
            a.text(x, y + 21 + i * 19, s, 14.5, t["soft"], anchor=anchor)

    a.text(12, 30, "a", 24, weight=700)
    a.text(40, 30, "Every day at 06:00 UTC, on its own", 20, weight=700)
    X = (90, 265, 440, 615, 790)
    for x, (h, ls) in zip(X, (("New rows", ("15 from the", "data stream")), ("Store", ("SQLite, with time", "and batch number")), ("Clean", ("fill the gaps,", "cap extreme values")),
                              ("Features", ("32 facts and", "5 built from them")), ("Compare", ("the newest 105 with", "the reference")))):
        node(x, 82, h, ls)
    for x, y in zip(X, X[1:]):
        a.arrow(x + 72, 98, y - 72, 98)
    a.arrow(790, 134, 790, 176, 590, 176)
    a.text(580, 172, "Did more than 15%", 16, weight=700, anchor="end")
    a.text(580, 192, "of the features change?", 16, weight=700, anchor="end")
    a.arrow(500, 206, 500, 252)
    a.text(510, 234, "yes", 15, t["soft"])
    node(500, 274, "Retrain XGBoost", ("5-fold test, new reference",), t["one"])
    a.arrow(396, 180, 230, 180, 230, 252)
    a.text(240, 234, "every day, whatever the answer", 15, t["soft"])
    node(230, 274, "Refit K-means", ("number of groups by silhouette",), t["group"])
    a.arrow(612, 280, 688, 280)
    a.drawing(696, 232, 62, 82, "database.svg")
    a.text(768, 268, "Saved models", 16, weight=700)
    a.text(768, 289, "and reports", 14.5, t["soft"])
    a.arrow(230, 304, 230, 344, 727, 344, 727, 318)

    a.line(12, 366, 868, 366, t["line"])
    a.text(12, 404, "b", 24, weight=700)
    a.text(40, 404, "When someone asks about one patient", 20, weight=700)
    a.drawing(36, 454, 88, 112, "visit.png")
    node(80, 594, "One patient", ("facts sent to the", "web service (FastAPI)"))
    a.arrow(146, 500, 176, 500, 176, 462, 214, 462)
    a.arrow(146, 540, 176, 540, 176, 590, 214, 590)
    a.drawing(222, 424, 76, 76, "network.svg")
    node(312, 450, "XGBoost", ("chance of a positive biopsy", "and the 5 facts behind it (SHAP)"), t["one"], "start")
    for i, (x, y) in enumerate(((232, 580), (247, 571), (243, 595), (262, 586), (278, 600), (288, 612), (272, 615))):
        a.dot(x, y, 6.5, t["group"] if i < 4 else t["bg"], t["bg"] if i < 4 else t["group"])
    node(312, 580, "K-means", ("the risk group this", "patient is closest to"), t["group"], "start")
    a.arrow(530, 462, 556, 462, 556, 512, 584, 512)
    a.arrow(530, 590, 556, 590, 556, 534, 584, 534)
    a.text(592, 519, "Take the more", 17, weight=700)
    a.text(592, 540, "urgent of the two", 17, weight=700)
    a.arrow(736, 524, 754, 524)
    for i, (c, w, s) in enumerate((("low", "Routine", "3 years"), ("mid", "Early", "12 months"), ("bad", "Refer now", "colposcopy"))):
        a.dot(774, 462 + i * 62, 9, t[c])
        a.text(792, 460 + i * 62, w, 16, weight=700)
        a.text(792, 479 + i * 62, s, 14.5, t["soft"])
    a.text(12, 690, "Chance under 30%: routine. 30 to 60%: early. 60% or more: refer now.", 15, t["soft"])
    a.text(12, 714, "Drawings of the visit and the network are illustrations; the dots show the idea of groups, not real patients.", 14, t["soft"])
    return a.svg()


def service(theme):
    start = date.fromisoformat(DAYS[0]["date"])
    repeat = next(int(r["day"]) for r in DAYS if int(r["rows_held"]) > PATIENTS)
    switch = next(int(r["day"]) for r in DAYS if int(r["reference_rows"]) > 1000)
    trained = [(int(r["day"]), float(r["reported_cv_auc"])) for r in DAYS if r["retrained"] == "1"]
    before = [r for r in DAYS if int(r["day"]) < switch]
    after = DAYS[len(before):]
    assert all(r["drift_alarm"] == "1" for r in after)
    alarms = sum(r["drift_alarm"] == "1" for r in before)
    a = Art(theme, 880, 700, f"What {len(DAYS)} days of running showed",
            f"a, the reported AUC rises from {trained[0][1]:.2f} to {trained[-1][1]:.2f} after patients begin to repeat on day {repeat}; with each patient counted once it is {ONCE['auc']:.2f}. "
            f"b, drift alarms on {alarms} of {len(before)} days before the reference passes 1,000 rows and on all {len(after)} days after.")
    t = a.t

    def at(day):
        return 74 + (day - 1) / (len(DAYS) - 1) * 560

    def ticks(y):
        for day in (1, 10, 20, 30, 43):
            when = date.fromordinal(start.toordinal() + day - 1)
            a.line(at(day), y, at(day), y + 5)
            a.text(at(day), y + 22, f"{when.day} {when:%b}", 14, t["soft"], anchor="middle")

    def up(v):
        return 296 - (v - .45) / .5 * 220
    a.text(12, 30, "a", 24, weight=700)
    a.text(40, 30, "The reported score rose when patients began to repeat", 20, weight=700)
    a.box(at(repeat) - 6, 62, at(43) - at(repeat) + 18, 234, t["zone"])
    lo, hi = ONCE["interval"]
    a.add(f'<rect x="68" y="{up(hi):.1f}" width="578" height="{up(lo) - up(hi):.1f}" fill="{t["one"]}" fill-opacity=".14"/>')
    a.line(68, up(ONCE["auc"]), 646, up(ONCE["auc"]), t["one"], 2.5)
    a.line(68, 296, 646, 296)
    for v in (.5, .6, .7, .8, .9):
        a.text(60, up(v) + 5, f"{v:.1f}", 14, t["soft"], anchor="end")
        a.line(64, up(v), 68, up(v))
    a.text(68, 58, "AUC", 14, t["soft"], anchor="end")
    a.add(f'<polyline points="{" ".join(f"{at(x):.1f},{up(v):.1f}" for x, v in trained)}" fill="none" stroke="{t["bad"]}" stroke-width="1.8"/>')
    for x, v in trained:
        a.dot(at(x), up(v), 5.5, t["bad"])
    a.text(at(repeat) + 2, 82, f"from day {repeat}: the same patients again", 14, t["soft"])
    a.text(662, up(trained[-1][1]) + 2, f"{trained[-1][1]:.2f} reported", 17, t["bad"], 700)
    a.text(662, up(trained[-1][1]) + 23, "some patients are both", 15)
    a.text(662, up(trained[-1][1]) + 42, "learned from and tested on", 15)
    a.text(662, up(ONCE["auc"]) + 2, f"{ONCE['auc']:.2f} each patient once", 17, t["one"], 700)
    a.text(662, up(ONCE["auc"]) + 23, f"95% interval {lo:.2f} to {hi:.2f}", 15)
    a.text(80, 82, "one dot: one retraining", 14, t["soft"])
    ticks(296)

    base = 620

    def high(v):
        return base - v / .7 * 200
    a.text(12, 376, "b", 24, weight=700)
    a.text(40, 376, "The drift alarm stuck when the reference passed 1,000 rows", 20, weight=700)
    a.box(at(switch) - 6, 400, at(43) - at(switch) + 18, base - 400, t["zone"])
    for r in DAYS:
        on = r["drift_alarm"] == "1"
        v = max(float(r["share_drifted"]), .004)
        a.box(at(int(r["day"])) - 4.5, high(v), 9, base - high(v), t["bad"] if on else t["soft"])
    a.line(68, high(.15), 646, high(.15), t["ink"], 1.5, "5 4")
    a.line(68, base, 646, base)
    for v in (0, .2, .4, .6):
        a.text(60, high(v) + 5, f"{v:.0%}", 14, t["soft"], anchor="end")
        a.line(64, high(v), 68, high(v))
    a.text(at(18), high(.15) - 8, "alarm above 15% of features", 14)
    ticks(base)
    unchanged = {r["reference_rows"]: r for r in EVAL["drift_check_on_unchanged_patients"]}
    a.text(662, 436, f"{len(after)} of {len(after)} days: alarm", 17, t["bad"], 700)
    for i, s in enumerate(("Above 1,000 rows the tool", "switches to another test.", "It then calls almost any", "group of 15 “changed”.")):
        a.text(662, 459 + i * 19, s, 15)
    a.text(662, 556, f"{alarms} of {len(before)} days: alarm", 17, weight=700)
    a.text(662, 579, "before the switch", 15)
    a.text(12, 676, f"Our check with patients who had not changed: {unchanged[1000]['alarms']} false alarms in 40 at 1,000 rows, {unchanged[1001]['alarms']} in 40 at 1,001 rows.", 15, t["soft"])
    return a.svg()


def extension(theme):
    a = Art(theme, 880, 404, "The planned extension to TCGA-CESC, not built yet",
            "Ten steps. New: get records from the Genomic Data Commons, save clinical data, define 3-year survival, choose features. Changed: features. Unchanged: store, clean, XGBoost and SHAP, drift check, web service.")
    t = a.t
    steps = [("Get records", "Genomic Data", "Commons", 2), ("Clinical table", "age, FIGO stage,", "treatment", 2), ("Define outcome", "alive at 3 years,", "if followed that long", 2), ("Store", "SQLite", "", 0), ("Clean", "gaps and", "extreme values", 0),
             ("Features", "stage in order,", "HPV, age group", 1), ("Choose features", "genetic algorithm,", "inside each fold", 2), ("Model", "XGBoost", "and SHAP", 0), ("Drift check", "Evidently", "", 0), ("Web service", "FastAPI", "", 0)]
    a.text(12, 30, "Planned, not built yet", 20, weight=700)
    for x, kind, word in ((470, 0, "as it is today"), (610, 1, "needs changes"), (750, 2, "new")):
        marker(a, x, 24, kind)
        a.text(x + 18, 29, word, 15)
    for i, (h, s1, s2, kind) in enumerate(steps):
        x, y = 88 + (i % 5) * 176, 94 + (i // 5) * 164
        marker(a, x, y, kind)
        a.text(x, y + 38, h, 17, weight=700, anchor="middle")
        a.text(x, y + 59, s1, 14.5, t["soft"], anchor="middle")
        a.text(x, y + 78, s2, 14.5, t["soft"], anchor="middle")
        if i % 5 < 4:
            a.arrow(x + 22, y, x + 154, y)
    a.arrow(792, 184, 792, 210, 88, 210, 88, 240)
    a.text(12, 386, "Follow-up matters: a patient alive after one year cannot be counted as a 3-year survivor.", 15, t["soft"])
    return a.svg()


def marker(a, x, y, kind):
    c = (a.t["one"], a.t["mid"], a.t["group"])[kind]
    a.dot(x, y, 10, a.t["bg"] if kind else c, c)
    if kind == 1:
        a.add(f'<path d="M{x} {y - 10}a10 10 0 0 0 0 20z" fill="{c}"/>')


def draw():
    return {f"{f.__name__}-{m}.svg": f(m) for f in (opening, workflow, service, extension) for m in THEMES}


if __name__ == "__main__":
    for name, svg in draw().items():
        (OUT / name).write_text(svg, encoding="utf-8")
        print(name, len(svg))
