"""Tests de la lógica de predicción. Correr desde app/:  pytest"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import model_utils  # noqa: E402
import predictor  # noqa: E402
from predictor import (FIELDS, MODEL_FEATURES, build_input_row, explain, predict, raw_to_form,  # noqa: E402
                       load_bundle, input_warnings)


@pytest.fixture(scope="session")
def bundle():
    return load_bundle()


@pytest.fixture(scope="session")
def train_data():
    from export_model import get_split
    X_train, X_test, y_train, y_test = get_split()
    return X_train, y_train


def _representable(row, feats):
    try:
        for v in feats:
            raw_to_form(v, row[v])
        return True
    except ValueError:
        return False


# 1. El bundle carga y tiene los dos modelos con sus umbrales
def test_bundle_loads(bundle):
    assert set(bundle["models"]) == {"A", "B"}
    assert bundle["thresholds"] == {"A": 0.26, "B": 0.22}
    assert bundle["features"]["A"] == model_utils.SCENARIO_A_FINAL
    assert bundle["features"]["B"] == model_utils.SCENARIO_B_FINAL
    assert len(bundle["features"]["A"]) == 25 and len(bundle["features"]["B"]) == 41
    for m in ("A", "B"):
        assert hasattr(bundle["models"][m]["pipeline"], "predict_proba")
    for m in ("A", "B"):
        assert len([c for c in bundle["example_cases"] if c["model"] == m]) == 3


# 2. Todo en NaN funciona y devuelve una probabilidad válida
@pytest.mark.parametrize("model", ["A", "B"])
def test_all_missing(bundle, model):
    row = build_input_row({}, model)
    assert list(row.columns) == MODEL_FEATURES[model]
    assert row.isna().all(axis=None)
    res = predict(row, model, bundle)
    assert 0.0 < res["probability"] < 1.0
    assert res["high_risk"] == (res["probability"] >= res["threshold"])
    assert input_warnings(row, model, bundle)["too_many_missing"]


# 3. La probabilidad de predict() coincide con pipeline.predict_proba sobre la fila original del Excel
@pytest.mark.parametrize("model", ["A", "B"])
def test_matches_pipeline_on_train_rows(bundle, train_data, model):
    X_train, _ = train_data
    feats = MODEL_FEATURES[model]
    pipe = bundle["models"][model]["pipeline"]
    rows = [i for i in X_train.index if _representable(X_train.loc[i], feats)][:25]
    assert len(rows) >= 10
    for i in rows:
        original = X_train.loc[[i], feats]
        expected = pipe.predict_proba(original)[0, 1]
        # Ida y vuelta por el formulario: crudo -> etiqueta en español -> crudo
        form = {v: raw_to_form(v, original.iloc[0][v]) for v in feats}
        row = build_input_row(form, model)
        if model == "B" and str(original.iloc[0]["Appendix_on_US"]).strip().lower() == "no":
            # Sin apéndice visualizado la app no admite diámetro: comparamos con la fila original sin diámetro
            original = original.copy()
            original["Appendix_Diameter"] = np.nan
            expected = pipe.predict_proba(original)[0, 1]
        got = predict(row, model, bundle)["probability"]
        assert got == pytest.approx(expected, abs=1e-12), f"fila {i}"


# 4. Intercepto + suma de contribuciones = logit de la probabilidad
@pytest.mark.parametrize("model", ["A", "B"])
def test_explanation_adds_up(bundle, train_data, model):
    X_train, _ = train_data
    feats = MODEL_FEATURES[model]
    cases = [build_input_row({}, model)]
    for i in [i for i in X_train.index if _representable(X_train.loc[i], feats)][:15]:
        cases.append(build_input_row({v: raw_to_form(v, X_train.loc[i, v]) for v in feats}, model))
    for row in cases:
        p = predict(row, model, bundle)["probability"]
        logit = math.log(p / (1 - p))
        ex = explain(row, model, bundle)
        # Lectura cruda: intercepto del modelo + coef × valor transformado
        assert ex.attrs["intercept"] + ex["raw_contribution"].sum() == pytest.approx(logit, abs=1e-6)
        # Lectura de la app: valor base (paciente promedio de train) + contribuciones centradas
        assert ex.attrs["base_logit"] + ex["contribution"].sum() == pytest.approx(logit, abs=1e-6)
        # Stool se resume en una sola fila y cada variable del modelo aparece una vez
        assert list(ex.index) == feats


def test_explanation_flags_imputed(bundle):
    row = build_input_row({"CRP": 85, "Peritonitis": "Localizada"}, "B")
    ex = explain(row, "B", bundle)
    assert not ex.loc["CRP", "imputed"] and ex.loc["CRP", "display"] == "PCR: 85 mg/L"
    assert ex.loc["Peritonitis", "display"] == "Defensa / peritonitis: Localizada"
    assert ex.loc["WBC_Count", "status"] == "imputed"
    assert ex.loc["Enteritis", "status"] == "not_reported"


# 5. Cada opción del formulario se traduce a un valor crudo que recode_features acepta
def test_every_form_option_is_accepted_by_recode():
    for var, f in FIELDS.items():
        assert var in model_utils.SCENARIO_B_FINAL
        if f.kind == "number":
            values = [None, f.min_value, f.max_value]
        else:
            values = f.choices
        for v in values:
            raw = predictor.to_raw(var, v)
            col = pd.Series([raw], dtype="float64" if f.kind == "number" else "object")
            out = model_utils.recode_features(pd.DataFrame({var: col}))  # no debe lanzar ValueError
            if f.kind == "choice" and var not in model_utils.NOMINAL and not pd.isna(raw):
                assert not pd.isna(out[var].iloc[0])
    # Todas las variables de los dos modelos tienen campo en el formulario
    assert set(model_utils.SCENARIO_B_FINAL) == set(FIELDS)


def test_diameter_ignored_if_appendix_not_seen():
    row = build_input_row({"Appendix_on_US": "No", "Appendix_Diameter": 9.0}, "B")
    assert pd.isna(row.loc[0, "Appendix_Diameter"])


def test_unknown_option_rejected():
    with pytest.raises(ValueError):
        build_input_row({"Peritonitis": "Quizás"}, "A")


def test_out_of_range_warning(bundle):
    row = build_input_row({"CRP": 900}, "A")
    w = input_warnings(row, "A", bundle)
    assert [o["variable"] for o in w["out_of_range"]] == ["CRP"]
