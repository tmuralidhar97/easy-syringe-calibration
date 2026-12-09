from __future__ import annotations

from collections.abc import Mapping

import streamlit as st

MOVEMENT_FORMATS = {
    "mm": "%.3f",
    "motor revolutions": "%.5f",
    "full steps": "%g",
    "microsteps": "%g",
}


def number_columns(formats: Mapping[str, str]) -> dict:
    return {
        name: st.column_config.NumberColumn(format=display_format)
        for name, display_format in formats.items()
    }


def format_xyz(position: tuple[float, float, float]) -> str:
    return f"({', '.join(f'{coordinate:.2f}' for coordinate in position)})"


def format_steps(value: float) -> str:
    return f"{value:,.3f}".rstrip("0").rstrip(".")
