"""Lógica de predicción de la app, sin nada de Streamlit.

- FIELDS: definición de cada campo del formulario (etiqueta en español, opciones y su valor crudo del Excel,
  unidad, texto de ayuda traducido de la hoja "Data Summary").
- load_bundle(): carga artifacts/model_bundle.joblib (lo genera export_model.py).
- build_input_row(): traduce lo cargado en el formulario a una fila con los valores crudos que espera el pipeline.
- predict(), explain(), input_warnings(): resultado, contribución de cada variable y avisos de calidad del dato.

La recodificación a números, la imputación y el escalado los hace el propio pipeline del notebook.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import model_utils  # noqa: F401  (necesario antes de cargar el pipeline: pickle referencia model_utils.recode_features)
from model_utils import SCENARIO_A_FINAL, SCENARIO_B_FINAL, US_FINDINGS, CONTINUOUS

APP_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = APP_DIR / "artifacts" / "model_bundle.joblib"
MODEL_CARD_PATH = APP_DIR / "model_card.json"

SIN_DATO = "Sin dato"
NO_REPORTADO = "No reportado"
MISSING_LABELS = (SIN_DATO, NO_REPORTADO)

UNCERTAINTY_MARGIN = 0.10      # zona de incertidumbre: |p - umbral| < 0.10 (sección 7 del notebook)
MISSING_WARNING_FRACTION = 0.30

MODEL_FEATURES = {"A": SCENARIO_A_FINAL, "B": SCENARIO_B_FINAL}
MODEL_NAMES = {
    "A": "Modelo A · sin ecografía",
    "B": "Modelo B · con ecografía",
}


# ---------------------------------------------------------------------------
# Definición de los campos del formulario
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Field:
    var: str                       # nombre de la columna en el Excel
    label: str                     # etiqueta en pantalla
    short: str                     # etiqueta corta (gráficos)
    section: str
    kind: str                      # "number" | "choice"
    help: str = ""
    unit: str = ""
    options: tuple = ()            # ((etiqueta en español, valor crudo), ...) sin incluir la opción de faltante
    missing_label: str = SIN_DATO
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    fmt: str = "%.1f"

    @property
    def choices(self) -> list:
        return [self.missing_label] + [o[0] for o in self.options]

    @property
    def label_to_raw(self) -> dict:
        return dict(self.options)

    @property
    def raw_to_label(self) -> dict:
        return {raw: lab for lab, raw in self.options}


SI_NO = (("Sí", "yes"), ("No", "no"))
URINE_OPTS = (("Negativo", "no"), ("+", "+"), ("++", "++"), ("+++", "+++"))
SUSP_OPTS = (("No", "no"), ("Sospechado", "suspected"), ("Sí", "yes"))

SECTIONS = [
    "Datos del paciente",
    "Síntomas (anamnesis)",
    "Examen físico",
    "Laboratorio: sangre",
    "Laboratorio: orina",
    "Ecografía",
]

_S = SECTIONS
FIELDS_LIST = [
    # --- Datos del paciente ---
    Field("Age", "Edad (años)", "Edad", _S[0], "number", "Calculada a partir de la fecha de nacimiento.",
          "años", min_value=0.0, max_value=18.0, step=0.5, fmt="%.1f"),
    Field("Sex", "Sexo", "Sexo", _S[0], "choice", "Sexo registrado.",
          options=(("Femenino", "female"), ("Masculino", "male"))),
    Field("Weight", "Peso (kg)", "Peso", _S[0], "number", "Peso del paciente.", "kg",
          min_value=0.0, max_value=200.0, step=0.5, fmt="%.1f"),
    # --- Síntomas ---
    Field("Migratory_Pain", "Dolor migratorio (inicio periumbilical y migración a fosa ilíaca derecha)",
          "Dolor migratorio", _S[1], "choice",
          "Dolor abdominal que suele comenzar en epigastrio o región periumbilical y migra al cuadrante "
          "inferior derecho.", options=SI_NO),
    Field("Lower_Right_Abd_Pain", "Dolor en fosa ilíaca derecha", "Dolor en FID", _S[1], "choice",
          "Dolor en fosa ilíaca derecha detectado a la palpación.", options=SI_NO),
    Field("Nausea", "Náuseas o vómitos", "Náuseas/vómitos", _S[1], "choice",
          "Sensación de náuseas o expulsión del contenido gástrico por la boca.", options=SI_NO),
    Field("Loss_of_Appetite", "Pérdida del apetito", "Pérdida del apetito", _S[1], "choice",
          "Anorexia: pérdida del apetito.", options=SI_NO),
    Field("Coughing_Pain", "Dolor al toser", "Dolor al toser", _S[1], "choice",
          "Dolor abdominal provocado por la tos forzada.", options=SI_NO),
    Field("Dysuria", "Disuria", "Disuria", _S[1], "choice",
          "Dolor u otra dificultad al orinar.", options=SI_NO),
    Field("Stool", "Deposiciones", "Deposiciones", _S[1], "choice",
          "Características de las deposiciones.",
          options=(("Normales", "normal"), ("Diarrea", "diarrhea"), ("Constipación", "constipation"))),
    # --- Examen físico ---
    Field("Contralateral_Rebound_Tenderness", "Dolor de rebote contralateral", "Rebote contralateral",
          _S[2], "choice",
          "Dolor en el lado contralateral (habitualmente la fosa ilíaca derecha) al soltar la presión sobre el "
          "abdomen (habitualmente en la fosa ilíaca izquierda).", options=SI_NO),
    Field("Psoas_Sign", "Signo del psoas", "Signo del psoas", _S[2], "choice",
          "Dolor abdominal provocado por la extensión de la cadera.", options=SI_NO),
    Field("Peritonitis", "Defensa abdominal / peritonitis a la palpación", "Defensa / peritonitis",
          _S[2], "choice",
          "Contractura de los músculos de la pared abdominal detectada a la palpación, generalmente por "
          "inflamación. El modelo considera la presencia de defensa: localizada y generalizada pesan igual.",
          options=(("No", "no"), ("Localizada", "local"), ("Generalizada", "generalized"))),
    Field("Body_Temperature", "Temperatura corporal (°C)", "Temperatura", _S[2], "number",
          "Medida con termómetro rectal o en el conducto auditivo.", "°C",
          min_value=30.0, max_value=43.0, step=0.1, fmt="%.1f"),
    # --- Laboratorio: sangre ---
    Field("WBC_Count", "Leucocitos (×10³/µL)", "Leucocitos", _S[3], "number",
          "Número de leucocitos por unidad de volumen de sangre; parámetro de inflamación.", "×10³/µL",
          min_value=0.0, max_value=100.0, step=0.1, fmt="%.1f"),
    Field("Neutrophil_Percentage", "Neutrófilos (%)", "Neutrófilos", _S[3], "number",
          "Porcentaje de neutrófilos: glóbulos blancos maduros de la serie granulocítica.", "%",
          min_value=0.0, max_value=100.0, step=0.1, fmt="%.1f"),
    Field("Neutrophilia", "Neutrofilia", "Neutrofilia", _S[3], "choice",
          "Leucocitosis neutrofílica relativa (neutrófilos ≥ 75%), frecuente en infecciones bacterianas.",
          options=SI_NO),
    Field("RBC_Count", "Glóbulos rojos (×10⁶/µL)", "Glóbulos rojos", _S[3], "number",
          "Número de eritrocitos por unidad de volumen de sangre.", "×10⁶/µL",
          min_value=0.0, max_value=20.0, step=0.01, fmt="%.2f"),
    Field("Hemoglobin", "Hemoglobina (g/dL)", "Hemoglobina", _S[3], "number",
          "Nivel de hemoglobina, la proteína de los glóbulos rojos que transporta el oxígeno.", "g/dL",
          min_value=0.0, max_value=40.0, step=0.1, fmt="%.1f"),
    Field("RDW", "RDW (%)", "RDW", _S[3], "number",
          "Amplitud de distribución eritrocitaria: mide la variación de tamaño y volumen de los glóbulos rojos.",
          "%", min_value=0.0, max_value=100.0, step=0.1, fmt="%.1f"),
    Field("Thrombocyte_Count", "Plaquetas (×10³/µL)", "Plaquetas", _S[3], "number",
          "Número de plaquetas por unidad de volumen de sangre.", "×10³/µL",
          min_value=0.0, max_value=2000.0, step=1.0, fmt="%.0f"),
    Field("CRP", "Proteína C reactiva, PCR (mg/L)", "PCR", _S[3], "number",
          "Proteína producida por el hígado; se eleva en caso de inflamación, infección o lesión.", "mg/L",
          min_value=0.0, max_value=1000.0, step=1.0, fmt="%.0f"),
    # --- Laboratorio: orina ---
    Field("Ketones_in_Urine", "Cetonas en orina", "Cetonas en orina", _S[4], "choice",
          "Presencia de cuerpos cetónicos en orina, por ejemplo por ayuno o anorexia.", options=URINE_OPTS),
    Field("RBC_in_Urine", "Glóbulos rojos en orina", "Glóbulos rojos en orina", _S[4], "choice",
          "Sangre en orina. Referencia: negativo < 5 eritrocitos/µL; + ≈ 5–10/µL; ++ ≈ 25/µL; +++ ≈ 50/µL.",
          options=URINE_OPTS),
    Field("WBC_in_Urine", "Leucocitos en orina", "Leucocitos en orina", _S[4], "choice",
          "Leucocitos en orina, por ejemplo en una infección urinaria.", options=URINE_OPTS),
    # --- Ecografía (solo modelo B) ---
    Field("Appendix_on_US", "¿Se visualizó el apéndice?", "Apéndice visualizado", _S[5], "choice",
          "Si se logró visualizar el apéndice vermiforme durante la ecografía.", options=SI_NO),
    Field("Appendix_Diameter", "Diámetro del apéndice (mm)", "Diámetro del apéndice", _S[5], "number",
          "Diámetro externo máximo del apéndice. Solo se carga si el apéndice se visualizó.", "mm",
          min_value=0.0, max_value=40.0, step=0.1, fmt="%.1f"),
    Field("Free_Fluids", "Líquido libre", "Líquido libre", _S[5], "choice",
          "Líquido libre en la cavidad abdominal.", options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Appendix_Wall_Layers", "Capas de la pared apendicular", "Pared apendicular", _S[5], "choice",
          "Distribución y características de las capas de la pared del apéndice; se vuelven irregulares a "
          "medida que aumenta la inflamación.",
          options=(("Conservadas", "intact"), ("Alteradas", "raised")), missing_label=NO_REPORTADO),
    Field("Target_Sign", "Signo de la diana", "Signo de la diana", _S[5], "choice",
          "Corte axial del apéndice con centro líquido rodeado de mucosa y submucosa ecogénicas y muscular "
          "hipoecoica.", options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Appendicolith", "Apendicolito", "Apendicolito", _S[5], "choice",
          "Fecalito dentro del apéndice (por ejemplo, con sombra acústica).",
          options=SUSP_OPTS, missing_label=NO_REPORTADO),
    Field("Perforation", "Signos de perforación", "Signos de perforación", _S[5], "choice",
          "Signos ecográficos de perforación apendicular.",
          options=(("No", "no"), ("Sospechada", "suspected"), ("Sí", "yes")), missing_label=NO_REPORTADO),
    Field("Surrounding_Tissue_Reaction", "Reacción de tejidos periapendiculares", "Reacción periapendicular",
          _S[5], "choice",
          "Signos de inflamación en los tejidos que rodean al apéndice (por ejemplo, epiplón o grasa).",
          options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Appendicular_Abscess", "Absceso apendicular", "Absceso apendicular", _S[5], "choice",
          "Masa apendicular.", options=SUSP_OPTS, missing_label=NO_REPORTADO),
    Field("Pathological_Lymph_Nodes", "Ganglios linfáticos patológicos", "Ganglios patológicos", _S[5],
          "choice", "Ganglios intraabdominales aumentados de tamaño e inflamados.",
          options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Bowel_Wall_Thickening", "Engrosamiento de la pared intestinal", "Engrosamiento pared intestinal",
          _S[5], "choice", "Edema de la pared intestinal (> 2–3 mm en el intestino delgado).",
          options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Conglomerate_of_Bowel_Loops", "Conglomerado de asas", "Conglomerado de asas", _S[5], "choice",
          "Conglomerado de asas de intestino delgado como signo de inflamación intraperitoneal.",
          options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Ileus", "Íleo", "Íleo", _S[5], "choice",
          "Signos ecográficos de íleo paralítico (asas dilatadas, peristaltismo pendular o ausente).",
          options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Coprostasis", "Coprostasis", "Coprostasis", _S[5], "choice",
          "Impactación fecal en el colon.", options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Meteorism", "Meteorismo", "Meteorismo", _S[5], "choice",
          "Acumulación de gas en el intestino.", options=SI_NO[::-1], missing_label=NO_REPORTADO),
    Field("Enteritis", "Enteritis", "Enteritis", _S[5], "choice",
          "Signos ecográficos de gastroenteritis (por ejemplo, engrosamiento de la pared del íleon o "
          "peristaltismo aumentado).", options=SI_NO[::-1], missing_label=NO_REPORTADO),
]
FIELDS = {f.var: f for f in FIELDS_LIST}

# Etiquetas de las columnas one-hot de Stool (para la importancia global)
STOOL_COLUMN_LABELS = {
    "Stool_normal": "Deposiciones: normales",
    "Stool_diarrhea": "Deposiciones: diarrea",
    "Stool_constipation": "Deposiciones: constipación",
    "Stool_infrequent_sklearn": "Deposiciones: otras (infrecuentes)",
}


def fields_for_model(model: str) -> list:
    feats = MODEL_FEATURES[model]
    return [f for f in FIELDS_LIST if f.var in feats]


# ---------------------------------------------------------------------------
# Bundle y model card
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_bundle(path: str | Path = BUNDLE_PATH) -> dict:
    """Carga el bundle exportado por export_model.py. En la app se envuelve con st.cache_resource."""
    import joblib
    import sklearn

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Generalo con `python export_model.py` desde la carpeta app/.")
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        import warnings
        warnings.warn(
            f"El bundle se exportó con scikit-learn {bundle.get('sklearn_version')} y está corriendo "
            f"{sklearn.__version__}. Usá la misma versión o volvé a correr export_model.py.")
    return bundle


def load_model_card(path: str | Path = MODEL_CARD_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _bundle(bundle):
    return bundle if bundle is not None else load_bundle()


# ---------------------------------------------------------------------------
# Formulario -> fila cruda
# ---------------------------------------------------------------------------
def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value in MISSING_LABELS or value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def to_raw(var: str, value):
    """Traduce el valor de un campo del formulario al valor crudo del Excel (NaN si no hay dato)."""
    f = FIELDS[var]
    if _is_missing(value):
        return np.nan
    if f.kind == "number":
        return float(value)
    mapping = f.label_to_raw
    if value not in mapping:
        raise ValueError(f"{var}: opción desconocida {value!r}. Opciones: {f.choices}")
    return mapping[value]


def raw_to_form(var: str, raw):
    """Inversa de to_raw: valor crudo del Excel -> valor del widget del formulario."""
    f = FIELDS[var]
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return None if f.kind == "number" else f.missing_label
    if f.kind == "number":
        return float(raw)
    key = str(raw).strip().lower()
    if key not in f.raw_to_label:
        raise ValueError(f"{var}: el valor crudo {raw!r} no tiene una opción en el formulario")
    return f.raw_to_label[key]


def build_input_row(form_values: dict, model: str) -> pd.DataFrame:
    """DataFrame de una fila con exactamente las columnas (y el orden) que espera el modelo.

    form_values: {variable: valor del formulario}. Para campos numéricos un número o None; para campos de
    opciones la etiqueta en español ("Sí", "Localizada", "Sin dato"...). Las variables que no estén en
    form_values se toman como faltantes. Devuelve valores crudos (strings del Excel) y NaN donde no hay dato.
    """
    feats = MODEL_FEATURES[model]
    raw = {var: to_raw(var, form_values.get(var)) for var in feats}
    # Si el apéndice no se visualizó no hay diámetro que medir (sección 1.5 del notebook)
    if "Appendix_Diameter" in raw and raw.get("Appendix_on_US") == "no":
        raw["Appendix_Diameter"] = np.nan
    cols = {}
    for var in feats:
        if FIELDS[var].kind == "number":
            cols[var] = pd.Series([raw[var]], dtype="float64")
        else:
            cols[var] = pd.Series([raw[var]], dtype="object")
    return pd.DataFrame(cols, columns=feats)


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
def _pipe(model, bundle):
    return _bundle(bundle)["models"][model]["pipeline"]


def threshold(model: str, bundle=None) -> float:
    return float(_bundle(bundle)["thresholds"][model])


def predict(row: pd.DataFrame, model: str, bundle=None) -> dict:
    """Probabilidad estimada de cirugía, clase según el umbral y si cae en la zona de incertidumbre."""
    b = _bundle(bundle)
    pipe = _pipe(model, b)
    proba = float(pipe.predict_proba(row[MODEL_FEATURES[model]])[0, 1])
    thr = threshold(model, b)
    return {
        "model": model,
        "probability": proba,
        "threshold": thr,
        "high_risk": proba >= thr,
        "uncertain": abs(proba - thr) < UNCERTAINTY_MARGIN,
    }


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _source_var(col: str) -> str:
    return "Stool" if col.startswith("Stool_") else col


def imputation_values(model: str, bundle=None) -> dict:
    """Valor que usa el pipeline para cada variable cuando falta (estadístico aprendido en train)."""
    pre = _pipe(model, bundle).named_steps["preprocesar"]
    out = {}
    for name, block, cols in pre.transformers_:
        if name == "remainder" or len(cols) == 0:
            continue
        stats = block.named_steps["imputar"].statistics_
        for c, v in zip(cols, stats):
            out[c] = v
    return out


def _recoded_to_text(var: str, value) -> str:
    """Valor recodificado (o crudo, para Stool) -> texto en español para mostrar."""
    f = FIELDS[var]
    if f.kind == "number":
        return f"{f.fmt % float(value)} {f.unit}".strip()
    if var == "Stool":
        return f.raw_to_label.get(str(value), str(value))
    # Buscamos la primera opción del formulario que recodifica a ese número
    from model_utils import RECODE_MAPS, YES_NO
    mapping = RECODE_MAPS.get(var, YES_NO)
    for lab, raw in f.options:
        if mapping.get(raw) == value:
            return lab
    return str(value)


def value_text(var: str, raw) -> str:
    """Texto del valor cargado, por ejemplo 'PCR: 85 mg/L' -> '85 mg/L'."""
    f = FIELDS[var]
    if f.kind == "number":
        return f"{f.fmt % float(raw)} {f.unit}".strip()
    return f.raw_to_label.get(str(raw).strip().lower(), str(raw))


def explain(row: pd.DataFrame, model: str, bundle=None) -> pd.DataFrame:
    """Contribución de cada variable a la predicción de este paciente, en log-odds.

    contribución = coeficiente × valor transformado por el pipeline. Como las variables están estandarizadas
    con la media de train, cada contribución se lee respecto de un paciente promedio de train. Las columnas
    one-hot de Stool (que el pipeline no escala) se centran con su media de train para mantener esa misma
    lectura, y se suman en una sola fila "Deposiciones".

    Se cumple: base_logit + suma(contribución) = logit(probabilidad), y también
    intercepto + suma(coef × valor transformado) = logit(probabilidad). Ver attrs del DataFrame.
    """
    b = _bundle(bundle)
    info = b["models"][model]
    pipe = info["pipeline"]
    feats = MODEL_FEATURES[model]
    pre, clf = pipe.named_steps["preprocesar"], pipe.named_steps["modelo"]
    xt = np.asarray(pipe[:-1].transform(row[feats]))[0]
    names = list(pre.get_feature_names_out())
    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    centers = np.array([info["onehot_means"].get(n, 0.0) for n in names])
    raw_contrib = coef * xt                          # suma + intercepto = logit
    contrib = coef * (xt - centers)                  # respecto del paciente promedio de train
    base_logit = intercept + float(np.sum(coef * centers))

    imp = imputation_values(model, b)
    rows = {}
    for n, c, rc, cf in zip(names, contrib, raw_contrib, coef):
        var = _source_var(n)
        r = rows.setdefault(var, {"variable": var, "contribution": 0.0, "raw_contribution": 0.0,
                                  "coef_abs_sum": 0.0})
        r["contribution"] += float(c)
        r["raw_contribution"] += float(rc)
        r["coef_abs_sum"] += abs(float(cf))

    out = []
    for var in feats:
        r = rows[var]
        f = FIELDS[var]
        raw = row.iloc[0][var]
        missing = _is_missing(raw)
        is_us_finding = var in US_FINDINGS
        if missing:
            status = "not_reported" if is_us_finding else "imputed"
            shown = _recoded_to_text(var, imp[var]) if var in imp else ""
        else:
            status = "observed"
            shown = value_text(var, raw)
        if status == "observed":
            text = f"{f.short}: {shown}"
        elif status == "imputed":
            text = f"{f.short} (sin dato, se usó un valor típico)"
        else:
            text = f"{f.short} (no reportado, se tomó como no observado)"
        out.append({
            "variable": var,
            "label": f.short,
            "display": text,
            "value_text": shown,
            "status": status,
            "imputed": missing,
            "used_by_model": r["coef_abs_sum"] > 0,
            "contribution": r["contribution"],
            "raw_contribution": r["raw_contribution"],
        })
    df = pd.DataFrame(out).set_index("variable")
    proba = float(pipe.predict_proba(row[feats])[0, 1])
    df.attrs.update({"intercept": intercept, "base_logit": base_logit, "logit": _logit(proba),
                     "probability": proba, "base_probability": 1 / (1 + math.exp(-base_logit))})
    return df


def imputed_summary(row: pd.DataFrame, model: str, bundle=None) -> list:
    """Lista de datos faltantes que el modelo completó automáticamente, con el valor usado."""
    imp = imputation_values(model, bundle)
    out = []
    for var in MODEL_FEATURES[model]:
        if not _is_missing(row.iloc[0][var]):
            continue
        f = FIELDS[var]
        if var in US_FINDINGS:
            how = "no reportado → se tomó como no observado"
        elif var == "Appendix_Diameter" and row.iloc[0].get("Appendix_on_US") == "no":
            how = (f"apéndice no visualizado → se usó la mediana de train ({_recoded_to_text(var, imp[var])}); "
                   "el modelo sabe que no se vio por la variable «apéndice visualizado»")
        elif var in CONTINUOUS:
            how = f"se usó la mediana de train ({_recoded_to_text(var, imp[var])})"
        else:
            how = f"se usó el valor más frecuente en train ({_recoded_to_text(var, imp[var])})"
        out.append({"variable": var, "label": f.label, "how": how, "us_finding": var in US_FINDINGS})
    return out


def input_warnings(row: pd.DataFrame, model: str, bundle=None) -> dict:
    """Avisos de calidad del dato (no bloquean la predicción).

    - out_of_range: variables numéricas fuera del rango percentil 1–99 de train.
    - missing_fraction: fracción de campos con "Sin dato". Los hallazgos ecográficos en "No reportado" no
      cuentan, porque "no reportado" es un estado válido (así se entrenó el modelo).
    """
    b = _bundle(bundle)
    ranges = b["numeric_ranges"]
    r0 = row.iloc[0]
    out_of_range = []
    for var in MODEL_FEATURES[model]:
        if FIELDS[var].kind != "number" or _is_missing(r0[var]) or var not in ranges:
            continue
        lo, hi = ranges[var]["p01"], ranges[var]["p99"]
        v = float(r0[var])
        if v < lo or v > hi:
            f = FIELDS[var]
            out_of_range.append({"variable": var, "label": f.label, "value": v,
                                 "p01": lo, "p99": hi, "unit": f.unit, "fmt": f.fmt})
    counted = [v for v in MODEL_FEATURES[model] if v not in US_FINDINGS]
    # Diámetro sin dato porque el apéndice no se visualizó: no es un dato faltante
    if r0.get("Appendix_on_US") == "no" and "Appendix_Diameter" in counted:
        counted.remove("Appendix_Diameter")
    n_missing = sum(_is_missing(r0[v]) for v in counted)
    frac = n_missing / len(counted)
    return {"out_of_range": out_of_range, "n_missing": n_missing, "n_fields": len(counted),
            "missing_fraction": frac, "too_many_missing": frac > MISSING_WARNING_FRACTION}


def global_importance(model: str, bundle=None) -> pd.DataFrame:
    """Tabla de coeficientes (sección 8 del notebook) con etiquetas en español."""
    table = _bundle(bundle)["models"][model]["coef_table"].copy()
    table["label"] = [STOOL_COLUMN_LABELS.get(n, FIELDS[n].short if n in FIELDS else n) for n in table.index]
    return table
