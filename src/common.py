from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CV_Dataset"
CLASSES = ("corrosion", "crack", "foreign_object")
CLASS_RU = {"corrosion": "Коррозия", "crack": "Трещина / повреждение поверхности",
            "foreign_object": "Посторонний предмет"}
SEVERITIES = ("low", "medium", "high")
SEVERITY_RU = {"low": "Низкая", "medium": "Средняя", "high": "Высокая", None: "Не определена"}
