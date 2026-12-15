"""Демо: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import DefectAnalyzer, InputError, draw, load_image  # noqa: E402

st.set_page_config(page_title="Дефекты телеком-инфраструктуры", layout="wide")


@st.cache_resource
def analyzer() -> DefectAnalyzer:
    return DefectAnalyzer()


SEV_TEXT = {"high": "высокая", "medium": "средняя", "low": "низкая", None: "не определена"}
PRIORITY = {"high": "высокий", "medium": "средний", "low": "низкий"}
STATUS_TEXT = {
    "detected": "Похоже, есть дефекты",
    "no_detections": "Видимых дефектов не обнаружено. Это не значит, что объект исправен.",
    "retake": "Кадр не годится, нужно переснять",
}

st.title("Поиск дефектов телеком-инфраструктуры")
st.caption("Классы: коррозия, трещина / повреждение поверхности, посторонний предмет. "
           "Confidence - это уверенность модели, не вероятность аварии. "
           "Критичность - насколько срочно смотреть.")

files = st.file_uploader("Загрузите фото (JPEG/PNG)", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)


@st.cache_data
def test_examples() -> dict[str, Path]:
    import pandas as pd

    split = ROOT / "data" / "splits" / "assignment.csv"
    if not split.exists():
        return {}
    a = pd.read_csv(split)
    a = a[a["split"] == "test"]
    raw = ROOT / "data" / "raw" / "CV_Dataset"
    return {f"{r.image_id} {r.source}": raw / r.file for r in a.itertuples() if (raw / r.file).exists()}


examples = test_examples()
picked = st.sidebar.multiselect("Примеры из test (модель их не видела)",
                                list(examples)) if examples else []

inputs = [(up.name, up.getvalue()) for up in files or []]
inputs += [(name.split()[0] + ".jpg", examples[name].read_bytes()) for name in picked]

for up_name, data in inputs:
    st.divider()
    st.subheader(up_name)
    try:
        img = load_image(data)
    except InputError as exc:
        st.error(f"Ошибка ввода: {exc}")
        continue
    res = analyzer().analyze(img, Path(up_name).stem)
    annotated = draw(img, res)

    c1, c2 = st.columns(2)
    c1.image(img, caption="Оригинал", width="stretch")
    c2.image(annotated, caption="Результат (сплошная рамка: уверенно, пунктир: проверить)",
             width="stretch")

    msg = STATUS_TEXT[res["status"]]
    if res["status"] == "retake":
        st.error(msg + ": " + "; ".join(res["quality"]["reasons"]))
    elif res["status"] == "no_detections":
        st.info(msg)
    else:
        prio = PRIORITY[res["priority"]] if res["priority"] else "не определён (только спорные находки)"
        st.warning(f"{msg}. Приоритет кадра: **{prio}**" +
                   (", нужна ручная проверка" if res["needs_review"] else ""))
    if res["quality"]["status"] == "warn":
        st.caption("Предупреждение о качестве: " + "; ".join(res["quality"]["reasons"]))

    for d in res["detections"]:
        with st.container(border=True):
            a, b, c, e = st.columns([1, 3, 2, 3])
            a.markdown(f"### #{d['id']}")
            b.markdown(f"**{d['class_ru']}**  \n"
                       f"{'Уверенно' if d['state'] == 'confirmed' else 'Проверить'}, "
                       f"confidence {d['confidence']:.2f}")
            c.markdown(f"Критичность: **{SEV_TEXT[d['severity']]}**  \n`{d['severity_source']}`")
            e.markdown(f"{d['reason']}  \n**Действие:** {d['action']}")

    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    d1, d2 = st.columns(2)
    d1.download_button("Скачать JSON", json.dumps(res, ensure_ascii=False, indent=2),
                       file_name=f"{Path(up_name).stem}.json", mime="application/json", key=f"j{up_name}")
    d2.download_button("Скачать размеченный PNG", buf.getvalue(),
                       file_name=f"{Path(up_name).stem}_annotated.png", mime="image/png", key=f"p{up_name}")
    with st.expander("JSON-ответ"):
        st.json(res)
