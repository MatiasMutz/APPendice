"""Preprocesamiento y listas de variables copiados textualmente del notebook TP_Final_G3.ipynb.

No modificar: el modelo de la app tiene que ser exactamente el del notebook.
  - Bloques de variables y escenarios: secciones 1.2 y 1.6.
  - Recodificación y pipeline: sección 2 (Preprocesamiento).

`recode_features` tiene que vivir en este módulo (y no en __main__): el pipeline la usa a través de
FunctionTransformer(recode_features) y pickle/joblib guarda la función por referencia
("model_utils.recode_features"). Por eso la app hace `import model_utils` antes de cargar el modelo.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

# ---------------------------------------------------------------------------
# Sección 1.2: bloques de features y escenarios
# ---------------------------------------------------------------------------
DEMOGRAPHIC = ["Age", "Sex", "Height", "Weight", "BMI"]

CLINICAL = [
    "Migratory_Pain", "Lower_Right_Abd_Pain", "Contralateral_Rebound_Tenderness",
    "Ipsilateral_Rebound_Tenderness", "Coughing_Pain", "Psoas_Sign", "Peritonitis",
    "Nausea", "Loss_of_Appetite", "Body_Temperature", "Dysuria", "Stool",
]

LABORATORY = [
    "WBC_Count", "Neutrophil_Percentage", "Neutrophilia", "RBC_Count", "Hemoglobin",
    "RDW", "Thrombocyte_Count", "CRP",
    "Ketones_in_Urine", "RBC_in_Urine", "WBC_in_Urine",
]

ULTRASOUND = [
    "US_Performed", "Appendix_on_US", "Appendix_Diameter", "Free_Fluids",
    "Appendix_Wall_Layers", "Target_Sign", "Appendicolith", "Perfusion", "Perforation",
    "Surrounding_Tissue_Reaction", "Appendicular_Abscess", "Pathological_Lymph_Nodes",
    "Bowel_Wall_Thickening", "Conglomerate_of_Bowel_Loops", "Ileus", "Coprostasis",
    "Meteorism", "Enteritis",
]

SCENARIO_A = DEMOGRAPHIC + CLINICAL + LABORATORY                 # triage temprano: sin ecografía
SCENARIO_B = SCENARIO_A + ULTRASOUND                             # con ecografía

# ---------------------------------------------------------------------------
# Sección 1.6: decisiones a partir del EDA
# ---------------------------------------------------------------------------
DROP_AFTER_EDA = {
    "Ipsilateral_Rebound_Tenderness": "faltante asociado 100% a cirugía (artefacto de registro); imputarla distorsiona la variable",
    "Height": "redundante con Age y Weight (rho 0.87-0.89)",
    "BMI": "redundante con Weight (rho 0.88) y difícil de interpretar en niños sin percentiles",
    "Perfusion": "92% de faltantes y etiquetas de convenciones de carga distintas",
    "US_Performed": "no hacer la ecografía es consecuencia de una decisión ya tomada (14 de 17 casos sin eco se operaron); además el modelo B se usa después de la eco",
}

SCENARIO_A_FINAL = [c for c in SCENARIO_A if c not in DROP_AFTER_EDA]
SCENARIO_B_FINAL = [c for c in SCENARIO_B if c not in DROP_AFTER_EDA]

# ---------------------------------------------------------------------------
# Sección 2: Preprocesamiento
# ---------------------------------------------------------------------------
YES_NO = {"no": 0, "yes": 1}
URINE = {"no": 0, "+": 1, "++": 2, "+++": 3}
SUSPECTED_OR_YES = {"no": 0, "suspected": 1, "not excluded": 1, "yes": 1}

# Reagrupaciones decididas en 1.5 (por significado clínico y por las tasas de cirugía en train)
RECODE_MAPS = {
    "Sex": {"female": 0, "male": 1},
    "Peritonitis": {"no": 0, "local": 1, "generalized": 1},
    "Ketones_in_Urine": URINE,
    "RBC_in_Urine": URINE,
    "WBC_in_Urine": URINE,
    "Perforation": SUSPECTED_OR_YES,
    "Appendicolith": SUSPECTED_OR_YES,
    "Appendicular_Abscess": SUSPECTED_OR_YES,
    "Appendix_Wall_Layers": {"intact": 0, "raised": 1, "partially raised": 1, "upset": 1},
}
NOMINAL = ["Stool"]  # sin orden natural, va con one-hot


def recode_features(X: pd.DataFrame) -> pd.DataFrame:
    """Pasa el texto a números con reglas fijas. No aprende nada de los datos, así que no puede filtrar
    información del test. Los NaN se mantienen y se imputan después, dentro del pipeline."""
    X = X.copy()
    for col in X.columns:
        if col in NOMINAL or pd.api.types.is_numeric_dtype(X[col]):
            continue
        s = X[col].str.strip().str.lower()
        mapping = RECODE_MAPS.get(col, YES_NO)
        mapped = s.map(mapping)
        unmapped = s.notna() & mapped.isna()
        if unmapped.any():
            raise ValueError(f"{col}: valores sin mapear {s[unmapped].unique().tolist()}")
        X[col] = mapped.astype(float)
    for col in NOMINAL:
        if col in X.columns:
            X[col] = X[col].str.strip().str.lower()
    return X


CONTINUOUS = [
    "Age", "Weight", "Body_Temperature", "WBC_Count", "Neutrophil_Percentage", "RBC_Count",
    "Hemoglobin", "RDW", "Thrombocyte_Count", "CRP", "Appendix_Diameter",
]
#Hallazgos que el ecografista registra cuando los ve: un NaN se interpreta como "no reportado" = 0
US_FINDINGS = [c for c in ULTRASOUND if c not in ("US_Performed", "Appendix_on_US", "Appendix_Diameter")]


def build_preprocessor(features: list) -> ColumnTransformer:
    cont = [c for c in CONTINUOUS if c in features]
    nominal = [c for c in NOMINAL if c in features]
    us = [c for c in US_FINDINGS if c in features]
    binary_ordinal = [c for c in features if c not in cont + nominal + us]
    blocks = [
        ("continuas", Pipeline([("imputar", SimpleImputer(strategy="median")),
                                ("escalar", StandardScaler())]), cont),
        ("binarias_ordinales", Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                                         ("escalar", StandardScaler())]), binary_ordinal),
        ("nominales", Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                         min_frequency=10, sparse_output=False))]), nominal),
    ]
    if us:
        blocks.append(("hallazgos_eco", Pipeline([("imputar", SimpleImputer(strategy="constant", fill_value=0)),
                                                  ("escalar", StandardScaler())]), us))
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def make_pipeline_for(features: list, model) -> Pipeline:
    return Pipeline([
        ("recodificar", FunctionTransformer(recode_features)),
        ("preprocesar", build_preprocessor(features)),
        ("modelo", model),
    ])
