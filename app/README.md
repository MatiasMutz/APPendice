# APPendice: apoyo a la decisión quirúrgica en dolor abdominal pediátrico

Interfaz gráfica (Streamlit) para los dos modelos finales del trabajo `TP_Final_G3.ipynb`
(dataset Regensburg Pediatric Appendicitis, Zenodo record 7669442). El médico carga los datos del
paciente y la app muestra la probabilidad estimada de que termine requiriendo cirugía, la
clasificación de riesgo y qué factores influyeron.

> **Herramienta de apoyo a la decisión clínica.** No es un diagnóstico ni una indicación quirúrgica.
> Prototipo académico, no validado para uso clínico real.

| Modelo | Cuándo se usa | Variables | Clasificador | Umbral |
|---|---|---|---|---|
| A · sin ecografía | al ingreso | 25 | `LogisticRegression(solver="liblinear", C=0.1, penalty="l1", max_iter=2000)` | 0.26 |
| B · con ecografía | después de la ecografía | 41 | `LogisticRegression(solver="liblinear", C=0.1, penalty="l2", max_iter=2000)` | 0.22 |

Los modelos se reproducen exactamente como en el notebook: mismas variables, preprocesamiento
(copiado textualmente en `model_utils.py`), hiperparámetros y umbrales. Se entrenan **solo con el
train** del notebook (split 80/20, `stratify=Management`, `random_state=42`: 624 / 156 filas).
El test no se usa.

## Estructura

```
streamlit_app.py         punto de entrada (Streamlit Cloud y uso local): ejecuta app/app.py
requirements.txt         apunta a app/requirements.txt
.streamlit/config.toml   tema visual
app/
  app.py                 interfaz Streamlit
  predictor.py           lógica de predicción (sin Streamlit): formulario → fila cruda, predict, explain
  model_utils.py         preprocesamiento copiado del notebook (secciones 1.2, 1.6 y 2)
  export_model.py        reproduce y verifica los modelos, genera artifacts/model_bundle.joblib
  model_card.json        métricas que muestra la app (editable)
  artifacts/             model_bundle.joblib (lo genera export_model.py)
  data/                  app_data.xlsx (se descarga solo)
  assets/                logo (SVG y PNG para el ícono de la pestaña)
  tests/test_predictor.py
```

## Paso a paso

Los pasos 1 a 4 se corren desde la carpeta `app/`. Requiere Python 3.11 o superior.

1. Crear y activar un entorno virtual:

   ```bash
   cd app
   ```

   ```bash
   python -m venv .venv
   ```

   ```bash
   source .venv/bin/activate
   ```

   (En Windows: `.venv\Scripts\activate`.)

2. Instalar las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. Exportar el modelo. Descarga `app_data.xlsx` a `data/` si no está, reproduce el split, entrena los
   dos pipelines e imprime las verificaciones contra el notebook (624/156 filas, coeficiente
   estandarizado de Peritonitis ≈ 1.057 en A y ≈ 0.907 en B, 10 coeficientes distintos de cero en A).
   Si algo no coincide, aborta sin generar el archivo.

   ```bash
   python export_model.py
   ```

4. Correr los tests:

   ```bash
   pytest
   ```

5. Lanzar la app **desde la raíz del repo** (así toma el tema de `.streamlit/config.toml`):

   ```bash
   cd ..
   ```

   ```bash
   streamlit run streamlit_app.py
   ```

   Si `artifacts/model_bundle.joblib` no existe, o se exportó con otra versión de scikit-learn, la app
   corre `export_model.py` sola al arrancar (con las mismas verificaciones) antes de mostrarse.

## Publicar en Streamlit Community Cloud

En *Deploy an app*: repositorio `MatiasMutz/APPendice`, rama `main`, *Main file path*
`streamlit_app.py`. En *Advanced settings* elegir **Python 3.12** (pandas 3 necesita 3.11 o más).
El modelo no se sube al repo: la primera vez que arranca, la app descarga el Excel de Zenodo y
reproduce el modelo (tarda unos segundos).

### Versión de scikit-learn

El pipeline se guarda con `joblib` (pickle). **La versión de scikit-learn tiene que ser la misma al
exportar el modelo y al usar la app** (está fijada en `requirements.txt`; el bundle guarda la versión
usada y la app avisa si no coincide). Si se cambia de versión, volver a correr `python export_model.py`.
Por el mismo motivo, `recode_features` vive en `model_utils.py`: pickle guarda la función por referencia,
así que la app hace `import model_utils` antes de cargar el modelo.

Con scikit-learn 1.8 o posterior, `LogisticRegression` avisa que `penalty` está deprecado (se eliminará
en 1.10). Se mantiene a propósito para usar exactamente los hiperparámetros del notebook; la
verificación de `export_model.py` confirma que los coeficientes coinciden.

## Cómo funciona la predicción

- **Valores crudos.** La interfaz muestra textos en español y los traduce a los valores del Excel
  (`"yes"`, `"local"`, `"+"`, …) antes de predecir. La recodificación a números la hace el pipeline.
- **Datos faltantes.** "Sin dato" manda `NaN` y el pipeline lo imputa como en el notebook: mediana
  para continuas, moda para binarias/ordinales y 0 (no observado) para los hallazgos ecográficos, cuya
  opción por defecto es "No reportado". Si el apéndice no se visualizó, el diámetro se manda como `NaN`.
- **Explicación.** La contribución de cada variable es coeficiente × valor transformado por el pipeline,
  en log-odds respecto de un paciente promedio de train (las variables están estandarizadas). Las
  columnas one-hot de Deposiciones, que el pipeline no escala, se centran con su media de train para
  mantener esa lectura y se suman en una sola. Se cumple `valor base + Σ contribuciones = logit(p)` y,
  sin centrar, `intercepto + Σ coef × valor transformado = logit(p)` (ambas cosas se testean).
- **Avisos.** Valor numérico fuera del rango percentil 1–99 de train, más del 30% de los datos clínicos
  y de laboratorio sin cargar (los hallazgos ecográficos "No reportado" no cuentan como faltantes) y
  zona de incertidumbre (probabilidad a menos de 0.10 del umbral).

## Actualizar las métricas

`model_card.json` tiene las métricas de validación en train (predicciones fuera del fold). Cuando se
haga la evaluación final en test, actualizar los números y poner `"es_test": true` y una nueva
`"descripcion"` en `origen_metricas`. La app los toma de ahí.
