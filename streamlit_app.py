"""Punto de entrada para Streamlit Community Cloud (y para correr la app desde la raíz del repo).

    streamlit run streamlit_app.py

La app vive en app/app.py; este archivo solo la ejecuta con app/ en el path, para que `import model_utils`
y `import predictor` funcionen (el pipeline guardado referencia model_utils.recode_features).
"""
import runpy
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
