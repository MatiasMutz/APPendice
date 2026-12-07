"""Reproduce los dos modelos finales del notebook TP_Final_G3.ipynb y los exporta para la app.

Uso (desde la carpeta app/):
    python export_model.py

- Carga data/app_data.xlsx (o lo descarga de Zenodo, record 7669442).
- Arma el target y el split exactamente como el notebook (secciones 1.1 y 1.3).
- Entrena los pipelines finales (sección 5) SOLO con X_train. El test no se usa.
- Verifica contra los valores del notebook y aborta si algo no coincide.
- Guarda artifacts/model_bundle.joblib.
"""
from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import model_utils
from model_utils import SCENARIO_A_FINAL, SCENARIO_B_FINAL, make_pipeline_for, recode_features

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
TABULAR_FILE = "app_data.xlsx"
DATA_URL = "https://zenodo.org/records/7669442/files/app_data.xlsx?download=1"
ARTIFACT_PATH = APP_DIR / "artifacts" / "model_bundle.joblib"

# --- Notebook, secciones 1.1 y 1.3 ---
TARGET = "Management"
SURGICAL_LABELS = ["primary surgical", "secondary surgical"]
DROP_LABELS = ["simultaneous appendectomy"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
BASELINE_SCORES = ["Alvarado_Score", "Paedriatic_Appendicitis_Score"]
KEEP_COLS = model_utils.SCENARIO_B + BASELINE_SCORES

# --- Modelos finales (sección 5) y umbrales (sección 6, máximo F2) ---
MODEL_SPECS = {
    "A": dict(features=SCENARIO_A_FINAL, C=0.1, penalty="l1"),
    "B": dict(features=SCENARIO_B_FINAL, C=0.1, penalty="l2"),
}
THRESHOLDS = {"A": 0.26, "B": 0.22}

# --- Valores de referencia del notebook (verificación) ---
EXPECTED = {
    "n_train": 624,
    "n_test": 156,
    "n_features": {"A": 25, "B": 41},
    "peritonitis_coef": {"A": 1.057, "B": 0.907},
    "coef_tol": 0.01,
    "nonzero_A": 10,
    "zero_A": 18,
}


# scikit-learn >= 1.8 avisa que `penalty` está deprecado en favor de `l1_ratio`. Se mantiene `penalty` a propósito
# para usar exactamente los hiperparámetros del notebook; el resultado es el mismo (lo confirma verify()).
warnings.filterwarnings("ignore", message=".*'penalty' was deprecated.*", category=FutureWarning)
warnings.filterwarnings("ignore", message="Inconsistent values: penalty=l1 with l1_ratio=0.0.*", category=UserWarning)


class NotebookMismatch(RuntimeError):
    pass


def load_raw_data() -> pd.DataFrame:
    """Carga la hoja 'All cases' desde data/ o la descarga de Zenodo."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = DATA_DIR / TABULAR_FILE
    if not path.exists():
        print(f"[descarga] {DATA_URL}")
        r = requests.get(DATA_URL, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"[ok] {TABULAR_FILE} guardado ({len(r.content) / 1024:.1f} kB)")
    else:
        print(f"[cache] {path}")
    return pd.read_excel(path, sheet_name="All cases")


def build_binary_target(df: pd.DataFrame, col: str = TARGET) -> pd.DataFrame:
    """Igual que el notebook: columna 'surgery' (1 = cirugía, 0 = conservador); descarta NaN y
    'simultaneous appendectomy'."""
    out = df.copy()
    out = out[out[col].notna() & ~out[col].isin(DROP_LABELS)].copy()
    out["surgery"] = out[col].isin(SURGICAL_LABELS).astype(int)
    return out


def get_split(df_raw: pd.DataFrame | None = None):
    """Reproduce el split del notebook. Devuelve X_train, X_test, y_train, y_test."""
    if df_raw is None:
        df_raw = load_raw_data()
    df = build_binary_target(df_raw)
    X = df[KEEP_COLS].copy()
    y = df["surgery"].copy()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=df["Management"], random_state=RANDOM_STATE)


def make_final_model(name: str):
    spec = MODEL_SPECS[name]
    clf = LogisticRegression(solver="liblinear", C=spec["C"], penalty=spec["penalty"], max_iter=2000)
    return make_pipeline_for(spec["features"], clf)


def coefficient_table(pipe) -> pd.DataFrame:
    """Copiada de la sección 8 del notebook."""
    pre, model = pipe.named_steps["preprocesar"], pipe.named_steps["modelo"]
    names = pre.get_feature_names_out()
    table = pd.DataFrame({"coef. estandarizado": model.coef_[0]}, index=names)
    table["tipo"], table["desvío (unidades originales)"] = "binaria/ordinal", np.nan
    for block_name, block, cols in pre.transformers_:
        if block_name == "remainder" or len(cols) == 0:
            continue
        if "escalar" in block.named_steps:
            table.loc[cols, "desvío (unidades originales)"] = block.named_steps["escalar"].scale_
        if block_name == "continuas":
            table.loc[cols, "tipo"] = "continua"
        if block_name == "nominales":
            table.loc[table.index.str.startswith(tuple(cols)), "desvío (unidades originales)"] = 1.0
    # Odds ratio: en continuas, por cada desvío más; en binarias/ordinales, por cada paso (de no a sí, o una cruz más)
    per_unit = table["coef. estandarizado"] / table["desvío (unidades originales)"]
    table["odds ratio"] = np.where(table["tipo"] == "continua",
                                   np.exp(table["coef. estandarizado"]), np.exp(per_unit))
    table["odds ratio por"] = np.where(table["tipo"] == "continua", "1 desvío más", "pasar de no a sí / un nivel más")
    table.loc[table["tipo"] != "continua", "desvío (unidades originales)"] = np.nan
    return table.reindex(table["coef. estandarizado"].abs().sort_values(ascending=False).index)


def _check(cond: bool, msg: str, failures: list):
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    if not cond:
        failures.append(msg)


def verify(X_train, X_test, models: dict, coef_tables: dict):
    print("\nVerificación contra el notebook:")
    failures = []
    _check(len(X_train) == EXPECTED["n_train"], f"train = {len(X_train)} filas (esperado {EXPECTED['n_train']})",
           failures)
    _check(len(X_test) == EXPECTED["n_test"], f"test = {len(X_test)} filas (esperado {EXPECTED['n_test']})",
           failures)
    for name in ("A", "B"):
        n = len(MODEL_SPECS[name]["features"])
        _check(n == EXPECTED["n_features"][name],
               f"modelo {name}: {n} variables (esperado {EXPECTED['n_features'][name]})", failures)
        coef = coef_tables[name].loc["Peritonitis", "coef. estandarizado"]
        exp = EXPECTED["peritonitis_coef"][name]
        _check(abs(coef - exp) <= EXPECTED["coef_tol"],
               f"modelo {name}: coef. estandarizado de Peritonitis = {coef:.3f} (esperado {exp} ± "
               f"{EXPECTED['coef_tol']})", failures)
    t = coef_tables["A"]["coef. estandarizado"]
    nz, z = int((t != 0).sum()), int((t == 0).sum())
    _check(nz == EXPECTED["nonzero_A"] and z == EXPECTED["zero_A"],
           f"modelo A: {nz} coeficientes distintos de cero y {z} en cero (esperado "
           f"{EXPECTED['nonzero_A']} y {EXPECTED['zero_A']})", failures)
    if failures:
        raise NotebookMismatch(
            "El modelo reproducido NO coincide con el del notebook. No se exporta nada.\n  - "
            + "\n  - ".join(failures)
            + f"\n(scikit-learn {sklearn.__version__}, pandas {pd.__version__})")
    print("  Todo coincide con el notebook.")


def _ui_representable(row: pd.Series, feats: list) -> bool:
    """True si todos los valores de la fila tienen una opción en el formulario de la app."""
    from predictor import FIELDS, raw_to_form
    for var in feats:
        try:
            raw_to_form(var, row[var])
        except ValueError:
            return False
        if FIELDS[var].kind == "number" and pd.notna(row[var]):
            f = FIELDS[var]
            if (f.min_value is not None and row[var] < f.min_value) or \
               (f.max_value is not None and row[var] > f.max_value):
                return False
    return True


def pick_example_cases(X_train: pd.DataFrame, y_train: pd.Series, pipe, thr: float, model: str) -> list:
    """3 casos de TRAIN (nunca del test) para el modelo indicado: alto, bajo y cerca del umbral.

    Se eligen entre pacientes con pocos datos faltantes en la parte clínica/laboratorio y cuyos valores
    se pueden cargar con las opciones del formulario."""
    feats = MODEL_SPECS[model]["features"]
    Xm = X_train[feats]
    proba = pd.Series(pipe.predict_proba(Xm)[:, 1], index=Xm.index)
    clinical = [c for c in SCENARIO_A_FINAL]
    n_missing = Xm[clinical].isna().sum(axis=1)
    ok = Xm.apply(lambda r: _ui_representable(r, feats), axis=1) & (n_missing <= 1) & Xm["Age"].between(4, 16)
    if model == "B":
        ok &= Xm["Appendix_on_US"].notna()
    cand = proba[ok]

    choices = [
        ("alto", "Probabilidad claramente alta", cand[cand >= 0.85].sort_values().index),
        ("bajo", "Probabilidad claramente baja", cand[cand <= 0.05].sort_values(ascending=False).index),
        ("umbral", "Cerca del umbral", (cand - thr).abs().sort_values().index),
    ]
    cases = []
    for key, title, idx in choices:
        if len(idx) == 0:
            raise NotebookMismatch(f"No se encontró un caso de ejemplo '{key}' del modelo {model} en train")
        i = idx[len(idx) // 2] if key != "umbral" else idx[0]
        row = Xm.loc[i]
        values = {}
        for var in feats:
            v = row[var]
            if isinstance(v, str):
                v = v.strip().lower()
            elif pd.isna(v):
                v = None
            else:
                v = float(v)
            values[var] = v
        cases.append({
            "key": f"{model}_{key}",
            "model": model,
            "title": title,
            "train_index": int(i),
            "raw_values": values,
            "probability": float(proba[i]),
            "surgery": int(y_train[i]),
        })
    return cases


def main() -> int:
    print(f"scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
    X_train, X_test, y_train, y_test = get_split()
    print(f"Split: train {len(X_train)} | test {len(X_test)} (el test no se usa en la app)")

    models, coef_tables, onehot_means = {}, {}, {}
    for name, spec in MODEL_SPECS.items():
        pipe = make_final_model(name)
        pipe.fit(X_train[spec["features"]], y_train)
        models[name] = pipe
        coef_tables[name] = coefficient_table(pipe)
        pre = pipe.named_steps["preprocesar"]
        Xt = pd.DataFrame(pipe[:-1].transform(X_train[spec["features"]]), columns=pre.get_feature_names_out())
        onehot_means[name] = {c: float(Xt[c].mean()) for c in Xt.columns if c.startswith("Stool_")}

    for name in ("A", "B"):
        nz = coef_tables[name][coef_tables[name]["coef. estandarizado"] != 0]
        print(f"\nModelo {name}: coeficientes distintos de cero ({len(nz)})")
        print(nz[["coef. estandarizado", "odds ratio"]].round(3).to_string())

    try:
        verify(X_train, X_test, models, coef_tables)
    except NotebookMismatch as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1

    # Percentiles 1 y 99 de train para cada variable numérica (avisos de valor fuera de rango)
    numeric = [c for c in model_utils.CONTINUOUS if c in SCENARIO_B_FINAL]
    ranges = {c: {"p01": float(X_train[c].quantile(0.01)), "p99": float(X_train[c].quantile(0.99)),
                  "median": float(X_train[c].median())} for c in numeric}

    cases = [c for name in ("A", "B")
             for c in pick_example_cases(X_train, y_train, models[name], THRESHOLDS[name], name)]
    print("\nCasos de ejemplo (de train):")
    for c in cases:
        print(f"  - Modelo {c['model']} · {c['title']}: índice {c['train_index']}, "
              f"probabilidad = {c['probability']:.3f}")

    bundle = {
        "models": {
            name: {
                "pipeline": models[name],
                "features": list(MODEL_SPECS[name]["features"]),
                "hyperparameters": {"solver": "liblinear", "C": MODEL_SPECS[name]["C"],
                                    "penalty": MODEL_SPECS[name]["penalty"], "max_iter": 2000},
                "coef_table": coef_tables[name],
                "intercept": float(models[name].named_steps["modelo"].intercept_[0]),
                "onehot_means": onehot_means[name],
            }
            for name in MODEL_SPECS
        },
        "thresholds": dict(THRESHOLDS),
        "features": {name: list(spec["features"]) for name, spec in MODEL_SPECS.items()},
        "numeric_ranges": ranges,
        "example_cases": cases,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "n_train": len(X_train),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_PATH)
    print(f"\n[ok] Bundle guardado en {ARTIFACT_PATH.relative_to(APP_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
