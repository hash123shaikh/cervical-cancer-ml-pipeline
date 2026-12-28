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
FIG = json.loads((ROOT / "docs/results/figures.json").read_text())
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
    node(312, 450, "XGBoost", ("score for a positive biopsy", "and the 5 facts behind it (SHAP)"), t["one"], "start")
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
    a.text(12, 690, "XGBoost score under 0.3: routine. 0.3 to 0.6: early. 0.6 or more: refer now.", 15, t["soft"])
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


MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
NAMES = {"age": "Age", "hormonal_contraceptives_years": "Years of hormonal contraception", "first_sexual_intercourse": "Age at first intercourse", "num_of_pregnancies": "Pregnancies",
         "num_sexual_partners": "Sexual partners", "smokes_packs_year": "Pack-years of smoking", "dx": "Any earlier diagnosis", "stds": "Any STD", "smokes_years": "Years of smoking",
         "iud_years": "Years with an IUD", "smokes": "Smokes", "stds_condylomatosis": "Genital warts", "stds_hiv": "HIV"}


def heading(a, x, y, letter, words):
    a.text(x, y, letter, 22, weight=700)
    a.text(x + 24, y, words, 17, weight=700)


def shade(a, x, y, w, h, color, opacity):
    a.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" fill-opacity="{opacity}"/>')


def code(a, x, y, s, size=12.5, weight=400, anchor="middle", fill=None):
    a.add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill or a.t["soft"]}" font-family="{MONO}">{s}</text>')


def system(theme):
    a = Art(theme, 880, 652, "System architecture",
            "One Docker container with four layers. Data: receive, store, clean, build features. Monitoring: compare and decide. Learning: K-means every day; XGBoost, its test and saving after an alarm. "
            "Serving: load, explain, combine, answer. Data, models, logs and reports are kept in folders on the host.")
    t = a.t
    X, top, H = (232, 412, 592, 772), 48, 136
    a.text(12, 28, "One Docker container, four layers", 20, weight=700)
    a.text(868, 28, "started by APScheduler, every day at 06:00 UTC", 14.5, t["soft"], anchor="end")
    layers = [("Data", "one", [("Receive", "data_generator.py", "15 patients a day"), ("Store", "ingestor.py", "SQLite, one ID per batch"), ("Clean", "preprocessor.py", "medians, cap at 99%"), ("Build features", "feature_engineer.py", "32 facts + 5 = 37")]),
              ("Monitoring", "mid", [None, None, ("Decide", "scheduler.py", "over 15% changed?"), ("Compare", "drift_detector.py", "K-S test, newest 105")]),
              ("Learning", "group", [("Save", "joblib, JSON", "models and reference"), ("Test", "trainer.py", "5 folds, copies together"), ("Train XGBoost", "trainer.py", "200 trees, depth 4"), ("Fit K-means", "risk_stratifier.py", "k = 2 to 5, silhouette")]),
              ("Serving", "low", [("Load", "predictor.py", "again if the file changed"), ("Explain", "predictor.py", "exact Tree SHAP"), ("Combine", "api.py", "more urgent one wins"), ("Answer", "api.py, FastAPI", "10 endpoints, port 8000")])]
    Y = [top + i * H for i in range(4)]
    for y, (name, color, nodes) in zip(Y, layers):
        shade(a, 12, y, 856, H - 24, t[color], .09)
        a.box(12, y, 5, H - 24, t[color])
        a.text(30, y + 60, name, 17, t[color], 700)
        for x, n in zip(X, nodes):
            if n:
                a.text(x, y + 42, n[0], 16.5, weight=700, anchor="middle")
                code(a, x, y + 63, n[1])
                a.text(x, y + 84, n[2], 13.5, anchor="middle")
    for i in (0, 3):
        for x, z in zip(X, X[1:]):
            a.arrow(x + 58, Y[i] + 37, z - 60, Y[i] + 37)
    a.arrow(772, Y[0] + 94, 772, Y[1] + 24)
    a.arrow(X[3] - 44, Y[1] + 37, X[2] + 36, Y[1] + 37)
    a.arrow(X[2] - 36, Y[1] + 37, X[1] + 46, Y[1] + 37)
    a.text(X[1] + 38, Y[1] + 34, "no: keep the", 14, t["soft"], anchor="end")
    a.text(X[1] + 38, Y[1] + 52, "present XGBoost model", 14, t["soft"], anchor="end")
    a.arrow(592, Y[1] + 94, 592, Y[2] + 24)
    a.text(602, Y[1] + 128, "yes", 14, t["soft"])
    a.arrow(772, Y[1] + 94, 772, Y[2] + 24)
    a.text(782, Y[1] + 128, "every day", 14, t["soft"])
    a.arrow(X[2] - 62, Y[2] + 37, X[1] + 24, Y[2] + 37)
    a.arrow(X[1] - 24, Y[2] + 37, X[0] + 26, Y[2] + 37)
    a.arrow(772, Y[2] + 94, 772, Y[2] + 104, 262, Y[2] + 104, 262, Y[2] + 91)
    a.arrow(214, Y[2] + 94, 214, Y[3] + 24)
    y = Y[3] + H + 8
    a.text(12, y, "Kept on the host:", 15, weight=700)
    for x, name, what in ((158, "data/", "patients and features"), (346, "models/", "both models, reference"), (552, "logs/", "every daily run"), (718, "reports/", "drift report")):
        code(a, x, y, name, 14, 700, "start", t["ink"])
        a.text(x, y + 20, what, 14, t["soft"])
    return a.svg()


def leakage(theme):
    r = EVAL["service_rows"]
    a = Art(theme, 880, 392, "How a repeated patient inflates the score",
            f"a, rows are dealt to five folds one by one, so copies of a patient are in the training part and in the test part; AUC {r['auc_as_the_service_tests']:.2f}. "
            f"b, all copies of a patient stay in one fold; AUC {r['auc_same_patient_kept_together']:.2f}.")
    t = a.t
    colors = {"A": t["one"], "B": t["group"], "C": t["mid"]}
    for x0, letter, head, folds, value, note, bad in ((12, "a", "Rows dealt one by one", ("Ad", "Be", "Afg", "Ch", "BCi"), r["auc_as_the_service_tests"], "the model has already seen patient A", True),
                                                      (464, "b", "Copies kept together", ("AAd", "ef", "BBg", "hi", "CC"), r["auc_same_patient_kept_together"], "every tested patient is new", False)):
        heading(a, x0, 28, letter, head)
        for i, fold in enumerate(folds):
            x, test = x0 + i * 81, i == 0
            shade(a, x, 64, 72, 150, t["bad"] if test and bad else t["one"] if test else t["soft"], .18 if test else .08)
            a.text(x + 36, 56, "test" if test else "train", 14, t["ink"] if test else t["soft"], 700 if test else 400, "middle")
            for j, who in enumerate(fold):
                known = who in colors
                a.dot(x + 36, 90 + j * 48, 15, colors[who] if known else t["bg"], colors[who] if known else t["soft"])
                if known:
                    a.text(x + 36, 95.5 + j * 48, who, 15, t["on"], 700, "middle")
        if bad:
            a.arrow(x0 + 185, 90, x0 + 157, 90, x0 + 157, 234, x0 + 6, 234, x0 + 6, 90, x0 + 20, 90, color=t["bad"])
        a.text(x0, 262, note, 15, t["bad"] if bad else t["one"], 700)
        a.text(x0, 312, f"AUC {value:.2f}", 30, t["bad"] if bad else t["one"], 700)
        a.text(x0 + 142, 311, f"on the same {r['rows']:,} rows", 15, t["soft"])
    a.text(12, 354, "Columns: the five folds; each takes its turn as the test. A, B and C: patients who came back. Open circles: patients seen once.", 14, t["soft"])
    a.text(12, 376, "A drawing of the idea; the two AUC values are measured. The corrected code works as in b.", 14, t["soft"])
    return a.svg()


def evaluation(theme):
    F = FIG
    m, n, pr = F["models"], F["patients"], F["precision_recall"]
    base = F["positive"] / n
    a = Art(theme, 880, 716, "How good is the model on patients it has not seen?",
            f"a, ROC curve, AUC {m['xgboost']['auc']:.2f}. b, precision-recall curve, average precision {pr['average_precision']:.2f} against {base:.3f} by chance. "
            f"c, scores are higher than the observed rate of positive biopsies. d, random forest {m['forest']['auc']:.2f}, XGBoost {m['xgboost']['auc']:.2f}, logistic regression {m['logistic']['auc']:.2f}.")
    t = a.t

    def frame(x0, y0, xs, ys, xl, yl, right=1.0, top=1.0):
        def fx(v):
            return x0 + v / right * 300

        def fy(v):
            return y0 - v / top * 220
        a.line(x0, y0, x0 + 300, y0)
        a.line(x0, y0, x0, y0 - 220)
        for v in xs:
            a.line(fx(v), y0, fx(v), y0 + 5)
            a.text(fx(v), y0 + 21, f"{v:g}", 13.5, t["soft"], anchor="middle")
        for v in ys:
            a.line(x0 - 5, fy(v), x0, fy(v))
            a.text(x0 - 9, fy(v) + 5, f"{v:g}", 13.5, t["soft"], anchor="end")
        a.text(x0 + 150, y0 + 42, xl, 14, t["soft"], anchor="middle")
        a.add(f'<text transform="translate({x0 - 46} {y0 - 110}) rotate(-90)" font-size="14" text-anchor="middle" fill="{t["soft"]}">{yl}</text>')
        return fx, fy

    def curve(fx, fy, c, top=1.0):
        pts = [(x, min(top, lo), min(top, mid), min(top, hi)) for x, lo, mid, hi in zip(F["grid"], c["range"][0], c["mean"], c["range"][1])]
        ring = [(fx(p[0]), fy(p[3])) for p in pts] + [(fx(p[0]), fy(p[1])) for p in pts[::-1]]
        a.add(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in ring)}" fill="{t["one"]}" fill-opacity=".18"/>')
        a.add(f'<polyline points="{" ".join(f"{fx(p[0]):.1f},{fy(p[2]):.1f}" for p in pts)}" fill="none" stroke="{t["one"]}" stroke-width="2.5"/>')

    q = (0, .25, .5, .75, 1)
    heading(a, 12, 28, "a", "It ranks patients a little better than chance")
    fx, fy = frame(74, 280, q, q, "share of negative biopsies flagged", "share of positive biopsies found")
    a.line(fx(0), fy(0), fx(1), fy(1), t["soft"], 1.5, "5 4")
    curve(fx, fy, F["roc"])
    a.text(fx(.56), fy(.23), f"AUC {m['xgboost']['auc']:.2f}", 17, t["one"], 700)
    a.text(fx(.56), fy(.23) + 20, "{:.2f} to {:.2f}".format(*m["xgboost"]["interval"]), 14)
    a.text(fx(.56), fy(.23) + 38, "dashed: coin toss", 14, t["soft"])

    heading(a, 460, 28, "b", "Most of its warnings are false alarms")
    fx, fy = frame(522, 280, q, (0, .1, .2, .3, .4, .5), "share of positive biopsies found", "share of warnings that are right", top=.5)
    a.line(fx(0), fy(base), fx(1), fy(base), t["soft"], 1.5, "5 4")
    curve(fx, fy, pr, .5)
    a.text(fx(.4), fy(.42), f"average precision {pr['average_precision']:.2f}", 17, t["one"], 700)
    a.text(fx(.4), fy(.42) + 20, "{:.2f} to {:.2f}".format(*pr["interval"]), 14)
    a.text(fx(.4), fy(.42) + 38, f"dashed: by chance, {base:.3f}", 14, t["soft"])

    heading(a, 12, 384, "c", "The score is not a true chance: it is too high")
    fx, fy = frame(74, 636, (0, .2, .4, .6), (0, .2, .4, .6), "mean score", "observed positive biopsies", .6, .6)
    a.line(fx(0), fy(0), fx(.6), fy(.6), t["soft"], 1.5, "5 4")
    for b in F["calibration"]:
        x = fx(b["mean_score"])
        a.line(x, fy(b["interval"][0]), x, fy(b["interval"][1]), t["one"], 2)
        a.dot(x, fy(b["rate"]), 6, t["one"])
    last = F["calibration"][-1]
    a.text(fx(.03), fy(.52), "dashed: score equals chance", 14, t["soft"])
    a.text(fx(last["mean_score"]), fy(last["interval"][1]) - 28, f"score {last['mean_score']:.2f},", 14, anchor="middle")
    a.text(fx(last["mean_score"]), fy(last["interval"][1]) - 10, f"observed {last['rate']:.2f}", 14, anchor="middle")

    heading(a, 460, 384, "d", "Simpler models do about as well")

    def at(v):
        return 610 + (v - .45) / .35 * 240
    rows = [("Random forest", m["forest"]), ("XGBoost", m["xgboost"]), ("Logistic regression", m["logistic"]), ("XGBoost, later 258", EVAL["first_600_then_later_patients"])]
    a.line(at(.5), 412, at(.5), 636, t["soft"], 1.5, "5 4")
    for i, (name, r) in enumerate(rows):
        y, ours = 446 + i * 53, name.startswith("XGB")
        c = t["one"] if ours else t["soft"]
        a.text(596, y + 5, name, 14.5, weight=700 if ours else 400, anchor="end")
        a.line(at(r["interval"][0]), y, at(r["interval"][1]), y, c, 2.5)
        a.dot(at(r["auc"]), y, 6.5, c)
        a.text(at(r["auc"]), y - 12, f"{r['auc']:.2f}", 14.5, weight=700, anchor="middle")
    a.line(at(.45), 636, at(.8), 636)
    for v in (.5, .6, .7, .8):
        a.line(at(v), 636, at(v), 641)
        a.text(at(v), 657, f"{v:.1f}", 13.5, t["soft"], anchor="middle")
    a.text(at(.625), 678, "AUC, with 95% interval", 14, t["soft"], anchor="middle")
    a.text(12, 706, f"{n} patients, {F['positive']} positive biopsies; 5-fold test, repeated 10 times. Shaded areas and bars: 95% intervals. c: five groups of about 172 patients.", 13, t["soft"])
    return a.svg()


def decision(theme):
    w = FIG["worked_example"]
    a = Art(theme, 880, 500, "From two answers to one recommendation",
            f"a, all combinations of the two models: the more urgent one sets the recall. b, for one invented patient, the facts add up from a starting value to a score of {w['score']:.2f}.")
    t = a.t
    heading(a, 12, 28, "a", "The rule: the more urgent one wins")
    tiers = (("low", "low", "3 years"), ("moderate", "mid", "12 months"), ("high", "bad", "refer now"))
    a.text(229, 62, "XGBoost score", 14.5, t["soft"], anchor="middle")
    for i, s in enumerate(("under 0.3", "0.3 to 0.6", "0.6 or more")):
        a.text(142 + i * 90, 88, s, 14, anchor="middle")
    a.text(12, 62, "K-means", 14.5, t["soft"])
    a.text(12, 80, "group", 14.5, t["soft"])
    for r, (name, _, _) in enumerate(tiers):
        unused = r == 1
        a.text(12, 143 + r * 82, name, 15, t["soft"] if unused else t["ink"])
        for c in range(3):
            _, color, word = tiers[max(r, c)]
            x, y = 100 + c * 90, 100 + r * 82
            shade(a, x, y, 84, 76, t["soft"] if unused else t[color], .07 if unused else .2)
            a.text(x + 42, y + 43, word, 14.5, t["soft"] if unused else t[color], 400 if unused else 700, "middle")
    a.add(f'<rect x="280" y="100" width="84" height="76" fill="none" stroke="{t["ink"]}" stroke-width="2.5"/>')
    for i, s in enumerate(("Outlined: the patient in b.", "Grey row: possible in the code, but the", "data have always formed two groups.")):
        a.text(12, 374 + i * 20, s, 14, t["soft"])

    heading(a, 410, 28, "b", "One invented patient, fact by fact")

    def at(v):
        return 664 + (v - .5) / 2.7 * 170

    def say(s):
        return f"{NAMES[s['feature']]}: " + ("yes" if s["feature"] == "smokes" else f"{s['value']:g}")
    y, now = 68, w["start"]
    a.text(650, y + 5, "Start, before any fact", 14.5, t["soft"], anchor="end")
    a.dot(at(now), y, 6, t["soft"])
    for name, v in [(say(s), s["shap"]) for s in w["steps"]] + [("All other facts", w["others"])]:
        y += 37
        a.text(650, y + 5, name, 14.5, anchor="end")
        a.line(at(now), y - 28, at(now), y - 9, t["line"], 1.5)
        a.box(min(at(now), at(now + v)), y - 9, abs(at(now + v) - at(now)), 18, t["mid"] if v > 0 else t["one"])
        a.text(max(at(now), at(now + v)) + 6, y + 5, f"{v:+.2f}".replace("-", "−"), 13.5)
        now += v
    y += 40
    a.line(at(now), y - 31, at(now), y, t["line"], 1.5)
    a.dot(at(now), y, 7.5, t["bad"])
    a.text(650, y + 6, f"Score {w['score']:.2f}: refer now", 17, t["bad"], 700, "end")
    a.line(at(.5), y + 20, at(3.2), y + 20)
    for v in (.5, 1, 1.5, 2, 2.5, 3):
        a.line(at(v), y + 20, at(v), y + 25)
        a.text(at(v), y + 41, f"{v:g}", 13.5, t["soft"], anchor="middle")
    a.text(at(1.85), y + 60, "log-odds", 14, t["soft"], anchor="middle")
    a.text(12, 488, "b: SHAP values. The start is high because the rare positive cases get extra weight in training. Yellow raises the score, blue lowers it.", 13.5, t["soft"])
    return a.svg()


def explain(theme):
    g = FIG["groups"]
    s, low, high = g["silhouette"], g["sizes"]["low"], g["sizes"]["high"]
    a = Art(theme, 880, 552, "What the two models look at",
            f"a, XGBoost relies most on {', '.join(NAMES[r['feature']].lower() for r in FIG['importance'][:3])}. b, two groups fit best, silhouette {s['2']:.2f}. "
            "c, the K-means groups are almost the same as having had a sexually transmitted disease or not.")
    t = a.t
    heading(a, 12, 28, "a", "XGBoost: the facts that move the score")

    def at(v):
        return 236 + v / .9 * 190
    for i, r in enumerate(FIG["importance"]):
        y = 68 + i * 39
        a.text(226, y + 5, NAMES[r["feature"]], 14.5, anchor="end")
        a.box(at(0), y - 9, at(r["mean"]) - at(0), 18, t["one"])
        a.line(at(r["range"][0]), y, at(r["range"][1]), y, t["ink"], 2)
    a.line(at(0), 48, at(0), 446)
    a.line(at(0), 446, at(.9), 446)
    for v in (0, .3, .6, .9):
        a.line(at(v), 446, at(v), 451)
        a.text(at(v), 467, f"{v:g}", 13.5, t["soft"], anchor="middle")
    a.text(at(.45), 489, "mean size of the SHAP value", 14, t["soft"], anchor="middle")

    heading(a, 480, 28, "b", "K-means: two groups fit best")
    for i, k in enumerate("2345"):
        x, h = 540 + i * 84, s[k] / .7 * 130
        a.box(x - 22, 196 - h, 44, h, t["group"] if k == "2" else t["line"])
        a.text(x, 188 - h, f"{s[k]:.2f}", 14.5, weight=700 if k == "2" else 400, anchor="middle")
        a.text(x, 215, f"{k} groups", 14, t["soft"], anchor="middle")
    a.line(500, 196, 838, 196)
    a.text(669, 238, "silhouette: higher means clearer groups", 14, t["soft"], anchor="middle")

    heading(a, 480, 290, "c", "Who is in the two groups")
    a.text(724, 322, f"low: {low['patients']}", 14.5, t["low"], 700, "end")
    a.text(860, 322, f"high: {high['patients']}", 14.5, t["bad"], 700, "end")
    prof = {p["feature"]: p for p in g["profile"]}
    rows = [(NAMES[f], prof[f]["low"], prof[f]["high"]) for f in ("stds", "stds_condylomatosis", "stds_hiv")] + [("Positive biopsy", low["positive"] / low["patients"], high["positive"] / high["patients"])]
    for i, (name, lo, hi) in enumerate(rows):
        y, strong = 352 + i * 32 + (14 if i == 3 else 0), 700 if i == 3 else 400
        a.text(480, y, name, 15, weight=strong)
        for x, v, c in ((620, lo, "low"), (756, hi, "bad")):
            a.box(x, y - 12, v * 44, 14, t[c])
            a.text(x + 104, y, f"{v:.1%}", 15, weight=strong, anchor="end")
    a.line(480, 432, 860, 432, t["line"])
    a.text(480, 494, "The high-risk group is, in practice, the patients", 15, weight=700)
    a.text(480, 514, "who have had a sexually transmitted disease.", 15, weight=700)
    a.text(12, 542, "a: SHAP values of unseen patients, in log-odds; thin lines: the middle 95% of 50 trained models. b and c: all 858 patients.", 13.5, t["soft"])
    return a.svg()


def draw():
    return {f"{f.__name__}-{m}.svg": f(m) for f in (opening, system, workflow, service, leakage, evaluation, decision, explain, extension) for m in THEMES}


if __name__ == "__main__":
    for name, svg in draw().items():
        (OUT / name).write_text(svg, encoding="utf-8")
        print(name, len(svg))
