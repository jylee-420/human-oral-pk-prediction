"""
_nb.py — tiny helper to assemble Jupyter notebooks from a list of cells.

Usage in a build script:
    from _nb import md, code, write_nb
    write_nb("01_dataset_construction.ipynb", [
        md("# Title"),
        code("import pandas as pd"),
    ])
"""
import json
from pathlib import Path


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.splitlines(keepends=True)}


def write_nb(path: str, cells: list):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    Path(path).write_text(json.dumps(nb, indent=1))
    print("wrote", path, f"({len(cells)} cells)")
