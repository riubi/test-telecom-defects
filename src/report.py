"""Сводные таблицы и графики из измеренных артефактов.

Запуск: python -m src.report
Читает data/labels/annotations.json, data/splits/*, reports/experiments.csv, reports/tuning_val.json,
reports/metrics_test.json, reports/severity_train.json. Пишет reports/RESULTS.md и reports/figures/*.png.
"""
from __future__ import annotations

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import CLASSES, ROOT, SEVERITIES  # noqa: E402

REP = ROOT / "reports"
FIG = REP / "figures"


def fmt(v, nd=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def data_section(ann: dict, man: pd.DataFrame) -> list[str]:
    assign = pd.read_csv(ROOT / "data" / "splits" / "assignment.csv")
    rows = []
    for src, part in man.groupby("source"):
        st = Counter()
        for i in part.index:
            a = ann[i]
            st["labeled_pos" if a["boxes"] else ("labeled_clean" if a["status"] == "labeled" else a["status"])] += 1
        rows.append({"источник": src, "кадров": len(part), "с дефектами": st["labeled_pos"],
                     "проверенных чистых": st["labeled_clean"], "исключено": st["excluded"],
                     "смаз (флаг)": int(part["flag_blur"].sum())})
    t1 = pd.DataFrame(rows)

    boxes = [(b["cls"], b.get("severity"), b["xyxy"]) for a in ann.values() for b in a["boxes"]]
    sev = pd.crosstab(pd.Series([c for c, _, _ in boxes], name="класс"),
                      pd.Series([s or "undefined" for _, s, _ in boxes], name="критичность"))
    sev = sev.reindex(columns=[s for s in (*SEVERITIES, "undefined") if s in sev.columns]).reset_index()

    split = pd.read_csv(REP.parent / "data" / "splits" / "summary.csv")
    xt = pd.crosstab(assign["source"], assign["split"])[["train", "val", "test"]].reset_index()

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    cnt = Counter(c for c, _, _ in boxes)
    ax[0].bar(list(cnt), list(cnt.values()), color=["#f08c00", "#1c9fd8", "#c2255c"])
    ax[0].set_title("Рамок по классам")
    areas = {c: [np.sqrt((x2 - x1) * (y2 - y1)) for k, _, (x1, y1, x2, y2) in boxes if k == c] for c in CLASSES}
    ax[1].hist([areas[c] for c in CLASSES], bins=15, label=list(CLASSES), stacked=True)
    ax[1].set_title("Размер рамки, √площади, px")
    ax[1].legend(fontsize=8)
    sev_plot = sev.set_index("класс")
    sev_plot.plot.bar(stacked=True, ax=ax[2], rot=0)
    ax[2].set_title("Критичность по классам")
    plt.tight_layout()
    plt.savefig(FIG / "data_distribution.png", dpi=120)
    plt.close()

    return ["## Данные", "", md_table(t1), "",
            f"Всего кадров: {len(man)}, в обучение и оценку вошли {sum(a['status'] == 'labeled' for a in ann.values())}, "
            f"рамок: {len(boxes)}.", "", "### Рамки по классам и критичности", "", md_table(sev), "",
            "### Разбиение (группы не пересекаются)", "", md_table(split), "", md_table(xt), "",
            "![Распределения](figures/data_distribution.png)", ""]


def experiments_section() -> list[str]:
    p = REP / "experiments.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    cols = ["experiment", "val_mAP50", "val_mAP50_95", "val_P", "val_R"] + \
        [c for c in df.columns if c.startswith("val_AP50_")] + ["latency_ms", "train_minutes"]
    t = df[[c for c in cols if c in df.columns]].copy()
    for c in t.columns[1:]:
        t[c] = t[c].map(lambda v: fmt(v, 3) if "ms" not in c and "min" not in c else fmt(v, 1))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["val_mAP50"], 0.4, label="mAP50")
    ax.bar(x + 0.2, df["val_mAP50_95"], 0.4, label="mAP50-95")
    ax.set_xticks(x, df["experiment"], rotation=15)
    ax.set_title("Эксперименты детектора (val)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "experiments_val.png", dpi=120)
    plt.close()
    out = ["## Эксперименты детектора (val, модель выбрана до открытия test)", "", md_table(t), "",
           "![Эксперименты](figures/experiments_val.png)", ""]
    sel_p = REP / "model_selection.json"
    if sel_p.exists():
        sel = json.loads(sel_p.read_text())
        rows = [{"эксперимент": n, "COCO mAP50-95 (val)": fmt(m["val_mAP50_95_point"]),
                 "95% ДИ (бутстреп)": f"[{fmt(m['val_mAP50_95_ci95'][0])}; {fmt(m['val_mAP50_95_ci95'][1])}]",
                 "P(лидер лучше)": fmt(m["p_leader_better"], 2), "задержка, мс": fmt(m["latency_ms"], 1)}
                for n, m in sel["models"].items()]
        rule = "\n".join(line.strip() for line in sel["rule"].split(":", 1)[-1].strip().splitlines())
        out += ["### Выбор модели с учётом шума", "", "Правило выбора (зафиксировано до открытия test):", "",
                rule, "", md_table(pd.DataFrame(rows)), "",
                f"Лидер: `{sel['leader']}`; неотличимы от лидера: {', '.join(f'`{x}`' for x in sel['tied_with_leader'])}; "
                f"**выбрана `{sel['chosen']}`**.", ""]
    tst = REP / "experiments_test.json"
    if tst.exists():
        d = json.loads(tst.read_text())
        rows = [{"эксперимент": n, **{k.replace("test_", ""): fmt(v) for k, v in m.items()}} for n, m in d.items()]
        out += ["### Все эксперименты на test (только для анализа, в выборе не участвовали)", "",
                md_table(pd.DataFrame(rows)), ""]
    return out


def test_section() -> list[str]:
    p = REP / "metrics_test.json"
    if not p.exists():
        return []
    m = json.loads(p.read_text())
    hi, lo = m["at_high_threshold"], m["at_low_threshold"]
    rows = []
    for c in CLASSES:
        ap = m["ap"]["per_class"].get(c, {})
        rows.append({"класс": c, "объектов": m["test_objects_per_class"].get(c, 0),
                     "AP50": fmt(ap.get("AP50")), "AP50-95": fmt(ap.get("AP50_95")),
                     "P@high": fmt(hi["per_class"][c]["precision"]), "R@high": fmt(hi["per_class"][c]["recall"]),
                     "F1@high": fmt(hi["per_class"][c]["f1"]), "R@low": fmt(lo["per_class"][c]["recall"])})
    t = pd.DataFrame(rows)
    ci = m["ap"].get("coco_style_mAP50_95_ci95")
    summary = pd.DataFrame([{
        "mAP50": fmt(m["ap"]["mAP50"]), "mAP50-95": fmt(m["ap"]["mAP50_95"]),
        "COCO mAP50-95 [95% ДИ]": f"{fmt(m['ap'].get('coco_style_mAP50_95'))} [{fmt(ci[0])}; {fmt(ci[1])}]" if ci else "-",
        "macro-F1 детекции": fmt(hi["macro_f1_detection"]), "precision": fmt(hi["precision"]),
        "recall": fmt(hi["recall"]), "средний IoU TP": fmt(hi["mean_iou_tp"]),
        "macro-F1 типа (совпавшие)": fmt(m["type_classification"]["macro_f1_on_matched"]),
        "задержка, мс/кадр": fmt(m["pipeline_latency_ms"], 1)}])

    cm = np.array(m["type_classification"]["confusion_rows_true_cols_pred"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, v, ha="center", va="center")
    ax.set_xticks(range(3), CLASSES, rotation=20)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("прогноз")
    ax.set_ylabel("эталон")
    ax.set_title("Тип дефекта (test, IoU≥0.5)")
    plt.tight_layout()
    plt.savefig(FIG / "confusion_type_test.png", dpi=120)
    plt.close()

    sev_rows = []
    for k in ("rules", "classifier", "class_default"):
        s = m["severity"].get(k)
        if s:
            sev_rows.append({"метод": k, "объектов": s["n"], "macro-F1": fmt(s["macro_f1"]),
                             "accuracy": fmt(s["accuracy"]),
                             "сквозная полнота high": fmt(s["high_recall_end_to_end"])})
    rob = pd.DataFrame([{"искажение": k, "mAP50": fmt(v["mAP50"]), "mAP50-95": fmt(v["mAP50_95"]),
                         "изменение mAP50, %": fmt(v.get("drop_mAP50_pct", 0.0), 1)}
                        for k, v in m["robustness"].items()])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    names = list(m["robustness"])
    ax.bar(range(len(names)), [m["robustness"][k]["mAP50"] for k in names], color="#4c6ef5")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_title("Устойчивость: mAP50 на искажённых копиях test")
    plt.tight_layout()
    plt.savefig(FIG / "robustness_test.png", dpi=120)
    plt.close()
    sl = pd.DataFrame([{"срез": k, "кадров": v["images"], "объектов": v["objects"], "mAP50": fmt(v["mAP50"]),
                        "precision": fmt(v["precision"]), "recall": fmt(v["recall"])}
                       for k, v in m["slices"].items()])
    out = ["## Итог на test (пороги и модель зафиксированы на val)", "", md_table(summary), "",
           md_table(t), "", "![Матрица ошибок](figures/confusion_type_test.png)", "",
           "### Критичность (верно найденные объекты с известным уровнем)", "", md_table(pd.DataFrame(sev_rows)), "",
           f"Режим в конвейере: `{m['severity_mode_used']}`. High в эталоне test: {m['severity']['high_total_gt']}.", "",
           "### Срезы по источникам", "", md_table(sl), ""]
    if "clean_slices" in m:
        cs = pd.DataFrame([{"срез": k, **v} for k, v in m["clean_slices"].items()])
        out += ["Чистые срезы (нет объектов, считаем ложные срабатывания на кадр):", "", md_table(cs), ""]
    out += ["### Устойчивость к искажениям", "", md_table(rob), "", "![Устойчивость](figures/robustness_test.png)", ""]
    return out


def main() -> None:
    ann = json.loads((ROOT / "data" / "labels" / "annotations.json").read_text())
    man = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_id")
    parts = ["# Результаты", "", "Файл собирает `python -m src.report` из `reports/*.json`.", ""]
    parts += data_section(ann, man)
    parts += experiments_section()
    sev = REP / "severity_train.json"
    if sev.exists():
        s = json.loads(sev.read_text())
        parts += ["## Классификатор критичности (val, эталонные вырезки)", "",
                  f"Вырезок train/val: {s['train_crops']}/{s['val_crops']}. macro-F1 правил: "
                  f"{fmt(s['val_macro_f1_rules'])}, EfficientNet-B0: {fmt(s['val_macro_f1_classifier_best'])} "
                  "(эпоха выбрана по val, оценка оптимистична).", ""]
    parts += test_section()
    (REP / "RESULTS.md").write_text("\n".join(parts))
    print("reports/RESULTS.md written")


if __name__ == "__main__":
    main()
