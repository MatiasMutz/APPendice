"""APPendice · Interfaz de apoyo a la decisión clínica (apendicitis pediátrica).

Correr desde la carpeta app/:
    streamlit run app.py

La lógica de predicción vive en predictor.py; acá solo está la interfaz.
"""
from __future__ import annotations

import math
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

import model_utils  # noqa: F401  (tiene que importarse antes de cargar el pipeline)
import predictor as P

st.set_page_config(
    page_title="APPendice · Apoyo a la decisión clínica",
    page_icon=str(Path(__file__).parent / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Paleta (validada con el validador de dataviz: contraste y separación para daltonismo)
# ---------------------------------------------------------------------------
PRIMARY = "#0F7C86"
INK = "#1E2A35"
MUTED = "#5B6B78"
GRID = "#E3E9ED"
RISK_HIGH = "#D65A47"     # coral: sube el riesgo / riesgo alto
RISK_LOW = "#008E9B"      # verde azulado: baja el riesgo / riesgo bajo
RISK_MID = "#C98A1B"      # ámbar: zona de incertidumbre
BAND_HIGH, BAND_MID, BAND_LOW = "#FBE3DE", "#FBEFD6", "#DDF1F2"
NEUTRAL_BAR = "#7A8794"

DISCLAIMER = (
    "<b>Herramienta de apoyo a la decisión clínica.</b> No constituye un diagnóstico ni una indicación "
    "quirúrgica. El resultado debe ser revisado por el equipo médico, que toma la decisión final tras evaluar "
    "al paciente. Prototipo académico, no validado para uso clínico real."
)

CSS = f"""
<style>
[data-testid="stHeader"] {{ display: none; }}
.block-container {{ padding-top: 5.6rem; padding-bottom: 3rem; max-width: 100%; }}
.disclaimer-banner {{
  position: fixed; top: 0; left: 0; right: 0; z-index: 999990;
  background: #FFF7E8; border-bottom: 1px solid #F0D9A8; color: #5A4208;
  padding: .7rem 1.5rem; font-size: .92rem; line-height: 1.35;
  display: flex; gap: .7rem; align-items: center; justify-content: center;
  box-shadow: 0 2px 10px rgba(30,42,53,.06);
}}
.disclaimer-banner svg {{ flex: 0 0 auto; }}
.app-header {{ display: flex; align-items: center; gap: 1.1rem; margin: .2rem 0 1.2rem 0; }}
.app-header h1 {{ font-size: 2.05rem; margin: 0; padding: 0; color: {INK}; letter-spacing: -.01em; }}
.app-header .sub {{ color: {MUTED}; font-size: 1.05rem; margin-top: .15rem; }}
.model-badge {{
  display: inline-flex; align-items: center; gap: .45rem; padding: .35rem .8rem; border-radius: 999px;
  background: #E3F1F2; color: {PRIMARY}; font-weight: 600; font-size: .92rem;
}}
.model-badge.none {{ background: #EEF1F4; color: {MUTED}; font-weight: 500; }}
.section-title {{
  font-weight: 650; color: {INK}; font-size: 1.05rem; margin-bottom: .1rem;
  display: flex; align-items: center; gap: .5rem;
}}
.section-hint {{ color: {MUTED}; font-size: .86rem; margin-bottom: .4rem; }}
.prob-card {{ text-align: left; padding: .2rem 0 .3rem 0; }}
.prob-label {{ color: {MUTED}; font-size: .95rem; }}
.prob-value {{ font-size: 4.2rem; font-weight: 700; line-height: 1.05; letter-spacing: -.02em; }}
.verdict {{
  border-radius: .8rem; padding: .9rem 1.05rem; margin: .4rem 0 .7rem 0; line-height: 1.45;
  border: 1px solid transparent; display: flex; gap: .7rem; align-items: flex-start;
}}
.verdict b {{ font-weight: 650; }}
.verdict.high {{ background: #FCEBE7; border-color: #F2C3B9; color: #6E2418; }}
.verdict.low  {{ background: #E2F3F4; border-color: #B5DDE0; color: #0B4A50; }}
.verdict.mid  {{ background: #FDF3DF; border-color: #F0D49B; color: #5A4208; }}
.verdict svg {{ flex: 0 0 auto; margin-top: .15rem; }}
.context-line {{ color: {MUTED}; font-size: .92rem; margin: .2rem 0 .4rem 0; }}
.stale-note {{ color: {MUTED}; font-size: .9rem; }}
.metric-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: .6rem; }}
.metric-tile {{ background: #F6F9FA; border-radius: .7rem; padding: .7rem .8rem; }}
.metric-tile .k {{ color: {MUTED}; font-size: .8rem; }}
.metric-tile .v {{ font-size: 1.55rem; font-weight: 650; color: {INK}; }}
.placeholder-panel {{ color: {MUTED}; text-align: center; padding: 2.2rem 1rem; line-height: 1.5; }}
div[data-testid="stVerticalBlock"]:has(> div .results-anchor) {{
  position: sticky; top: 4.8rem; max-height: calc(100vh - 5.6rem); overflow-y: auto;
  padding-right: .3rem;
}}
@media (max-width: 1100px) {{
  .metric-grid {{ grid-template-columns: repeat(2, 1fr); }}
  div[data-testid="stVerticalBlock"]:has(> div .results-anchor) {{ position: static; max-height: none; }}
}}
</style>
"""

ICON_INFO = (f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#9A6B0C" stroke-width="2" '
             f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/>'
             f'<line x1="12" y1="16" x2="12" y2="11"/><circle cx="12" cy="8" r=".6" fill="#9A6B0C"/></svg>')


def _icon(kind: str) -> str:
    color = {"high": RISK_HIGH, "low": RISK_LOW, "mid": RISK_MID}[kind]
    if kind == "high":   # flecha hacia arriba
        body = '<path d="M12 19V5"/><path d="M5 12l7-7 7 7"/>'
    elif kind == "low":  # flecha hacia abajo
        body = '<path d="M12 5v14"/><path d="M19 12l-7 7-7-7"/>'
    else:                # triángulo de advertencia
        body = ('<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
                '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>')
    return (f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')


HEADER_SVG = f"""
<svg width="64" height="64" viewBox="0 0 64 64" role="img" aria-label="Cruz médica con un corazón">
  <circle cx="32" cy="32" r="31" fill="#E3F1F2"/>
  <path d="M26 12h12a2 2 0 0 1 2 2v12h12a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H40v10a2 2 0 0 1-2 2H26a2 2 0 0 1-2-2V42H12
           a2 2 0 0 1-2-2V28a2 2 0 0 1 2-2h12V14a2 2 0 0 1 2-2z" fill="{PRIMARY}"/>
  <path transform="translate(32 34) scale(1.35)" fill="#fff"
        d="M0 -2.2C-1.2 -4.4 -5 -4 -5 -1.1C-5 1.6 -2.2 3.4 0 5C2.2 3.4 5 1.6 5 -1.1C5 -4 1.2 -4.4 0 -2.2Z"/>
</svg>
"""


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _export_bundle():
    """Reproduce el modelo del notebook (descarga el Excel si hace falta) y guarda el bundle."""
    import export_model
    if export_model.main() != 0:
        raise RuntimeError("El modelo reproducido no coincide con el del notebook. Revisá los logs de "
                           "export_model.py.")
    P.load_bundle.cache_clear()


@st.cache_resource(show_spinner="Preparando el modelo. La primera vez tarda unos segundos…")
def get_bundle():
    """Carga el bundle. Si no existe, o se exportó con otra versión de scikit-learn, lo genera de nuevo
    con export_model.py (mismo split, mismos hiperparámetros y mismas verificaciones contra el notebook)."""
    import sklearn
    import warnings
    if not P.BUNDLE_PATH.exists():
        _export_bundle()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = P.load_bundle()
    if bundle.get("sklearn_version") != sklearn.__version__:
        _export_bundle()
        bundle = P.load_bundle()
    return bundle


@st.cache_data
def get_model_card():
    return P.load_model_card()


def key_of(var: str) -> str:
    return f"f_{var}"


def default_of(f: P.Field):
    return None if f.kind == "number" else f.missing_label


def init_state():
    for f in P.FIELDS_LIST:
        st.session_state.setdefault(key_of(f.var), default_of(f))
    st.session_state.setdefault("eco", None)
    st.session_state.setdefault("result", None)


def clear_form():
    for f in P.FIELDS_LIST:
        st.session_state[key_of(f.var)] = default_of(f)
    st.session_state["eco"] = None
    st.session_state["result"] = None


def load_case(case: dict):
    clear_form()
    for var, raw in case["raw_values"].items():
        st.session_state[key_of(var)] = P.raw_to_form(var, raw)
    st.session_state["eco"] = "Sí" if case["model"] == "B" else "No"
    st.session_state["result"] = None
    st.session_state["loaded_case"] = f"{P.MODEL_NAMES[case['model']]} · {case['title']}"


def current_form_values() -> dict:
    vals = {}
    for f in P.FIELDS_LIST:
        v = st.session_state.get(key_of(f.var))
        if f.kind == "choice" and v is None:     # el control segmentado se puede deseleccionar
            v = f.missing_label
        vals[f.var] = v
    return vals


def current_model():
    return {"Sí": "B", "No": "A"}.get(st.session_state.get("eco"))


# ---------------------------------------------------------------------------
# Formulario
# ---------------------------------------------------------------------------
SECTION_HINTS = {
    "Datos del paciente": "",
    "Síntomas (anamnesis)": "",
    "Examen físico": "",
    "Laboratorio: sangre": "Dejá vacío un valor que no tengas: el modelo lo completa con un valor típico.",
    "Laboratorio: orina": "",
    "Ecografía": "En los hallazgos, «No reportado» es la opción por defecto: así se entrenó el modelo "
                 "(un hallazgo que el ecografista no anotó se toma como no observado).",
}


def render_field(f: P.Field, disabled: bool = False):
    k = key_of(f.var)
    if f.kind == "number":
        st.number_input(
            f.label, min_value=f.min_value, max_value=f.max_value, step=f.step, format=f.fmt,
            key=k, placeholder="Sin dato", help=f.help, disabled=disabled,
        )
    else:
        st.segmented_control(f.label, f.choices, key=k, help=f.help, selection_mode="single")


def render_section(section: str, model: str | None):
    fields = [f for f in P.FIELDS_LIST if f.section == section]
    with st.container(border=True):
        st.markdown(f'<div class="section-title">{section}</div>', unsafe_allow_html=True)
        if SECTION_HINTS.get(section):
            st.markdown(f'<div class="section-hint">{SECTION_HINTS[section]}</div>', unsafe_allow_html=True)
        numbers = [f for f in fields if f.kind == "number"]
        choices = [f for f in fields if f.kind == "choice"]
        if section == "Ecografía":
            appendix_seen = st.session_state.get(key_of("Appendix_on_US"))
            c1, c2 = st.columns(2)
            with c1:
                render_field(P.FIELDS["Appendix_on_US"])
            with c2:
                no_seen = appendix_seen == "No"
                if no_seen:
                    st.session_state[key_of("Appendix_Diameter")] = None
                render_field(P.FIELDS["Appendix_Diameter"], disabled=no_seen)
                if no_seen:
                    st.caption("Apéndice no visualizado: el diámetro no se carga.")
            choices = [f for f in choices if f.var != "Appendix_on_US"]
            numbers = []
        if numbers:
            cols = st.columns(3 if len(numbers) >= 3 else len(numbers))
            for i, f in enumerate(numbers):
                with cols[i % len(cols)]:
                    render_field(f)
        # Los controles con opciones largas van a lo ancho para que no se corten
        def is_wide(f):
            return sum(len(c) for c in f.choices) + 4 * len(f.choices) > 30
        wide = [f for f in choices if is_wide(f)]
        narrow = [f for f in choices if not is_wide(f)]
        if narrow:
            cols = st.columns(2)
            for i, f in enumerate(narrow):
                with cols[i % 2]:
                    render_field(f)
        for f in wide:
            render_field(f)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def _base_layout(fig: go.Figure, height: int, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=24, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK)), showlegend=False, **kw,
    )
    return fig


def fmt_pct(prob: float, thr: float) -> str:
    """Porcentaje sin decimales, salvo que al redondear quede igual al umbral (p. ej. 21.9% vs 22%)."""
    if round(prob * 100) == round(thr * 100) or abs(prob - thr) < 0.005:
        return f"{prob * 100:.1f}%"
    return f"{prob * 100:.0f}%"


def risk_bar(prob: float, thr: float) -> go.Figure:
    p, t, m = prob * 100, thr * 100, P.UNCERTAINTY_MARGIN * 100
    fig = go.Figure()
    bands = [(0, max(t - m, 0), BAND_LOW), (max(t - m, 0), min(t + m, 100), BAND_MID), (min(t + m, 100), 100, BAND_HIGH)]
    for x0, x1, color in bands:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0.25, y1=0.75, fillcolor=color, line_width=0, layer="below")
    fig.add_shape(type="rect", x0=0, x1=100, y0=0.25, y1=0.75, line=dict(color=GRID, width=1), fillcolor="rgba(0,0,0,0)")
    fig.add_shape(type="line", x0=t, x1=t, y0=0.1, y1=0.9, line=dict(color=INK, width=2, dash="dot"))
    fig.add_annotation(x=t, y=1.0, text=f"Umbral {t:.0f}%", showarrow=False, yanchor="bottom",
                       font=dict(size=12, color=INK))
    color = RISK_HIGH if prob >= thr else RISK_LOW
    fig.add_trace(go.Scatter(
        x=[p], y=[0.5], mode="markers", marker=dict(size=22, color=color, line=dict(color="white", width=3),
                                                   symbol="circle"),
        hovertemplate=f"Paciente: {fmt_pct(prob, thr)}<extra></extra>"))
    fig.add_annotation(x=p, y=0.0, text=f"<b>{fmt_pct(prob, thr)}</b>", showarrow=False, yanchor="top",
                       font=dict(size=13, color=INK))
    _base_layout(fig, 120)
    fig.update_xaxes(range=[-2, 102], showgrid=False, zeroline=False, tickvals=[0, 25, 50, 75, 100],
                     ticktext=["0%", "25%", "50%", "75%", "100%"], tickfont=dict(color=MUTED, size=11))
    fig.update_yaxes(range=[-0.45, 1.3], visible=False)
    fig.update_layout(margin=dict(l=10, r=10, t=4, b=4))
    return fig


def factors_chart(ex) -> go.Figure | None:
    used = ex[ex["used_by_model"] & (ex["contribution"].abs() >= 0.005)]  # se omiten efectos despreciables
    up = used[used["contribution"] > 0].sort_values("contribution", ascending=False).head(5)
    down = used[used["contribution"] < 0].sort_values("contribution").head(5)
    if up.empty and down.empty:
        return None
    rows = list(down.sort_values("contribution", ascending=False).itertuples()) + \
        list(up.sort_values("contribution").itertuples())
    # Etiqueta en dos líneas cuando el dato fue imputado / no reportado, para no achicar el gráfico
    labels = [r.display.replace(" (", f"<br><span style='color:{MUTED};font-size:11px'>(") + "</span>"
              if r.status != "observed" else r.display for r in rows]
    values = [r.contribution for r in rows]
    colors = [RISK_HIGH if v > 0 else RISK_LOW for v in values]
    hover = [
        (f"<b>{r.display}</b><br>{'Sube' if r.contribution > 0 else 'Baja'} el riesgo"
         f"<br>Multiplica las chances (odds) por {math.exp(r.contribution):.2f}<extra></extra>")
        for r in rows
    ]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4),
        hovertemplate=hover, width=0.62,
    ))
    _base_layout(fig, 80 + 44 * len(rows))
    lim = max(abs(v) for v in values) * 1.12
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=MUTED, zerolinewidth=1.5,
                     gridcolor=GRID, tickfont=dict(color=MUTED, size=11),
                     title=dict(text="← baja el riesgo · sube el riesgo →", font=dict(size=12, color=MUTED)))
    fig.update_yaxes(tickfont=dict(size=12.5, color=INK), automargin=True)
    fig.update_layout(bargap=0.3)
    return fig


def importance_chart(table, top: int | None) -> go.Figure:
    t = table[table["coef. estandarizado"] != 0]
    if top:
        t = t.head(top)
    t = t.iloc[::-1]
    vals = t["coef. estandarizado"].tolist()
    colors = [RISK_HIGH if v > 0 else RISK_LOW for v in vals]
    hover = []
    for name, r in t.iterrows():
        per = "por cada desvío estándar más" if r["tipo"] == "continua" else "al pasar de no a sí (o un nivel más)"
        extra = ""
        if r["tipo"] == "continua" and not math.isnan(r["desvío (unidades originales)"]):
            unit = P.FIELDS[name].unit if name in P.FIELDS else ""
            extra = f"<br>1 desvío ≈ {r['desvío (unidades originales)']:.1f} {unit}"
        hover.append(f"<b>{r['label']}</b><br>Coeficiente estandarizado: {r['coef. estandarizado']:+.3f}"
                     f"<br>Odds ratio {r['odds ratio']:.2f} {per}{extra}<extra></extra>")
    fig = go.Figure(go.Bar(x=vals, y=t["label"], orientation="h", marker=dict(color=colors, cornerradius=4),
                           hovertemplate=hover, width=0.62))
    _base_layout(fig, 60 + 30 * len(t))
    lim = max(abs(v) for v in vals) * 1.1
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=MUTED, gridcolor=GRID,
                     title=dict(text="coeficiente estandarizado · coral = sube el riesgo, verde azulado = lo baja",
                                font=dict(size=12, color=MUTED)), tickfont=dict(color=MUTED, size=11))
    fig.update_yaxes(tickfont=dict(size=12.5), automargin=True)
    return fig


def alvarado_chart(comp: dict) -> go.Figure:
    items = list(comp["falsas_alarmas"].items())
    labels = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = [NEUTRAL_BAR if "Alvarado" in k else PRIMARY for k in labels]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4), width=0.55,
        text=[f"{v} falsas alarmas" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=13),
        hovertemplate="<b>%{y}</b><br>%{x} falsas alarmas<extra></extra>"))
    _base_layout(fig, 220)
    fig.update_xaxes(range=[0, max(vals) * 1.35], gridcolor=GRID, tickfont=dict(color=MUTED, size=11),
                     title=dict(text=f"Falsas alarmas para detectar el {comp['sensibilidad_objetivo']:.0%} de las cirugías "
                                     f"({comp['n_pacientes']} pacientes de train)", font=dict(size=12, color=MUTED)))
    fig.update_yaxes(tickfont=dict(size=13), automargin=True)
    return fig


# ---------------------------------------------------------------------------
# Panel de resultados
# ---------------------------------------------------------------------------
def render_results(bundle, card):
    st.markdown('<span class="results-anchor"></span>', unsafe_allow_html=True)
    model = current_model()
    res = st.session_state.get("result")

    st.button("Calcular riesgo", type="primary", use_container_width=True, icon=":material/monitor_heart:",
              disabled=model is None, on_click=compute, key="btn_calc_top")
    if model is None:
        st.markdown('<div class="placeholder-panel">Indicá primero si se realizó la ecografía abdominal.<br>'
                    'Eso define qué modelo se usa.</div>', unsafe_allow_html=True)
        return
    if res is None:
        st.markdown('<div class="placeholder-panel">Cargá los datos disponibles del paciente y presioná '
                    '<b>Calcular riesgo</b>.<br>Los campos sin dato se pueden dejar vacíos.</div>',
                    unsafe_allow_html=True)
        return

    if res["form"] != current_form_values() or res["model"] != model:
        st.warning("Los datos cambiaron desde el último cálculo. Presioná **Calcular riesgo** para actualizar "
                   "el resultado.", icon=":material/sync_problem:")

    m = res["model"]
    pred, ex, warn, imputed = res["pred"], res["explain"], res["warnings"], res["imputed"]
    prob, thr = pred["probability"], pred["threshold"]
    mc = card["modelos"][m]

    with st.container(border=True):
        st.markdown(f'<span class="model-badge">{P.MODEL_NAMES[m]}</span>', unsafe_allow_html=True)
        color = RISK_HIGH if pred["high_risk"] else RISK_LOW
        st.markdown(
            f'<div class="prob-card"><div class="prob-label">Probabilidad estimada de requerir cirugía</div>'
            f'<div class="prob-value" style="color:{color}">{fmt_pct(prob, thr)}</div></div>',
            unsafe_allow_html=True)
        st.plotly_chart(risk_bar(prob, thr), config=PLOTLY_CONFIG, use_container_width=True)

        if pred["high_risk"]:
            st.markdown(f'<div class="verdict high">{_icon("high")}<div><b>Riesgo alto de requerir cirugía.</b> '
                        'Se sugiere priorizar la evaluación por cirugía pediátrica.</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="verdict low">{_icon("low")}<div><b>Riesgo bajo de requerir cirugía.</b> '
                        'No descarta apendicitis. Mantener observación y reevaluación clínica según la '
                        'evolución.</div></div>', unsafe_allow_html=True)
        if pred["uncertain"]:
            st.markdown(f'<div class="verdict mid">{_icon("mid")}<div><b>Zona de incertidumbre.</b> El resultado '
                        f'está a menos de {P.UNCERTAINTY_MARGIN * 100:.0f} puntos del umbral y debe interpretarse '
                        'con especial cautela. En el análisis de errores, un tercio de los errores del modelo '
                        'estaban en esta zona.</div></div>', unsafe_allow_html=True)
        where = "test" if card["origen_metricas"].get("es_test", False) else "validación"
        st.markdown(f'<div class="context-line">Umbral del modelo: {mc["umbral"] * 100:.0f}%. Con este umbral, en '
                    f'{where} el modelo detectó el {mc["sensibilidad"] * 100:.0f}% de los pacientes que '
                    'terminaron operados.</div>', unsafe_allow_html=True)
        if m == "A":
            st.info("Estimación sin ecografía. Si se realiza la ecografía, se recomienda recalcular con esos datos.",
                    icon=":material/ecg_heart:")

    # Avisos de calidad del dato
    if warn["too_many_missing"]:
        st.warning(f"Faltan {warn['n_missing']} de {warn['n_fields']} datos clínicos y de laboratorio "
                   f"({warn['missing_fraction']:.0%}). La estimación es menos confiable.", icon=":material/info:")
    for o in warn["out_of_range"]:
        fmt = o["fmt"]
        st.warning(f"**{o['label']}: {fmt % o['value']} {o['unit']}**. Valor fuera del rango habitual de los "
                   f"datos con los que se entrenó el modelo ({fmt % o['p01']}–{fmt % o['p99']} {o['unit']}); "
                   "la estimación puede ser menos confiable.", icon=":material/info:")

    with st.container(border=True):
        st.markdown('<div class="section-title">¿Qué factores influyeron en este paciente?</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-hint">Las 5 variables que más subieron el riesgo (coral) y las 5 que más '
                    'lo bajaron (verde azulado), comparado con un paciente promedio de los datos de '
                    'entrenamiento.</div>', unsafe_allow_html=True)
        fig = factors_chart(ex)
        if fig is None:
            st.caption("Ninguna variable se aparta del paciente promedio.")
        else:
            st.plotly_chart(fig, config=PLOTLY_CONFIG, use_container_width=True)
        st.caption("El gráfico muestra asociaciones que el modelo aprendió de los datos, no causas. "
                   "Una variable puede pesar porque acompaña a otras que sí reflejan el proceso clínico.")
        with st.expander("Ver la tabla completa de contribuciones"):
            tbl = ex[ex["used_by_model"]].copy()
            tbl = tbl.reindex(tbl["contribution"].abs().sort_values(ascending=False).index)
            st.dataframe(
                tbl[["display", "contribution"]].rename(columns={"display": "Variable (valor)",
                                                                  "contribution": "Efecto (log-odds)"}),
                hide_index=True, use_container_width=True,
                column_config={"Efecto (log-odds)": st.column_config.NumberColumn(format="%+.3f")})
            unused = ex[~ex["used_by_model"]]["label"].tolist()
            if unused:
                st.caption("Variables que el modelo no usa (coeficiente en cero por la regularización L1): "
                           + ", ".join(unused) + ".")

    with st.expander(f"Datos faltantes que el modelo completó automáticamente ({len(imputed)})",
                     expanded=False, icon=":material/edit_note:"):
        if not imputed:
            st.write("No hubo datos faltantes.")
        clin = [i for i in imputed if not i["us_finding"]]
        us = [i for i in imputed if i["us_finding"]]
        if clin:
            st.markdown("\n".join(f"- **{i['label']}**: {i['how']}" for i in clin))
        if us:
            st.markdown("**Hallazgos ecográficos no reportados** (se toman como no observados): "
                        + ", ".join(i["label"] for i in us) + ".")


def compute():
    model = current_model()
    if model is None:
        return
    bundle = get_bundle()
    form = current_form_values()
    row = P.build_input_row(form, model)
    st.session_state["result"] = {
        "model": model,
        "form": form,
        "pred": P.predict(row, model, bundle),
        "explain": P.explain(row, model, bundle),
        "warnings": P.input_warnings(row, model, bundle),
        "imputed": P.imputed_summary(row, model, bundle),
    }


# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------
def tab_patient(bundle, card):
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with st.container(border=True):
            c1, c2 = st.columns([1.25, 1], vertical_alignment="bottom")
            with c1:
                st.segmented_control("¿Se realizó la ecografía abdominal?", ["Sí", "No"], key="eco",
                                     help="Sí → Modelo B (con ecografía, 41 variables). "
                                          "No → Modelo A (sin ecografía, 25 variables).")
            with c2:
                model = current_model()
                if model:
                    st.markdown(f'<span class="model-badge">Se usa el {P.MODEL_NAMES[model]}</span>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<span class="model-badge none">Modelo: elegí una opción</span>',
                                unsafe_allow_html=True)
            b1, b2, _ = st.columns([1.25, 1, 0.6])
            with b1:
                with st.popover("Cargar caso de ejemplo", icon=":material/person_search:", use_container_width=True):
                    st.caption("Pacientes reales del conjunto de entrenamiento.")
                    for m in ("A", "B"):
                        st.markdown(f"**{P.MODEL_NAMES[m]}**")
                        for case in [c for c in bundle["example_cases"] if c["model"] == m]:
                            st.button(case["title"], key=f"case_{case['key']}", on_click=load_case,
                                      args=(case,), use_container_width=True)
            with b2:
                st.button("Limpiar formulario", icon=":material/restart_alt:", on_click=clear_form,
                          use_container_width=True)
            if st.session_state.get("loaded_case") and st.session_state.get("result") is None:
                st.caption(f"Caso de ejemplo cargado: {st.session_state['loaded_case']}.")

        for section in P.SECTIONS:
            if section == "Ecografía" and model != "B":
                continue
            render_section(section, model)
        st.button("Calcular riesgo", type="primary", use_container_width=True, icon=":material/monitor_heart:",
                  disabled=model is None, on_click=compute, key="btn_calc_bottom")
    with right:
        render_results(bundle, card)


def tab_global(bundle):
    st.markdown("### Cómo decide el modelo")
    st.markdown(
        "Los dos modelos son **regresiones logísticas**: cada variable tiene un peso (coeficiente) que indica si "
        "sube o baja la probabilidad de cirugía y cuánto. Como todas las variables se llevan a la misma escala "
        "antes de entrenar, el tamaño de la barra permite comparar cuánto pesa cada una.\n\n"
        "Las variables con más peso son las que se esperan desde lo clínico: la **defensa abdominal / "
        "peritonitis**, la **PCR** y los **leucocitos**, es decir, los signos de inflamación local y general. "
        "En el **modelo B** se suman con mucho peso el **diámetro del apéndice** y los **hallazgos "
        "ecográficos** (reacción periapendicular, pared alterada, absceso, perforación); la enteritis baja el "
        "riesgo, porque sugiere otra causa para el dolor.")
    c1, c2 = st.columns(2, gap="large")
    for col, m in zip((c1, c2), ("A", "B")):
        table = P.global_importance(m, bundle)
        nz = int((table["coef. estandarizado"] != 0).sum())
        with col:
            with st.container(border=True):
                st.markdown(f'<span class="model-badge">{P.MODEL_NAMES[m]}</span>', unsafe_allow_html=True)
                if m == "A":
                    st.caption(f"La regularización L1 dejó {len(table) - nz} de {len(table)} columnas en cero: el "
                               f"modelo usa solo {nz}. Edad, sexo, temperatura y peso no intervienen.")
                    st.plotly_chart(importance_chart(table, None), config=PLOTLY_CONFIG, use_container_width=True)
                else:
                    show_all = st.toggle("Mostrar todas las variables", key="imp_all_B")
                    st.caption("Regularización L2: todas las variables tienen algún peso. "
                               + ("" if show_all else "Se muestran las 15 con más peso."))
                    st.plotly_chart(importance_chart(table, None if show_all else 15), config=PLOTLY_CONFIG,
                                    use_container_width=True)
                with st.expander("Ver tabla de coeficientes"):
                    t = table[table["coef. estandarizado"] != 0][["label", "coef. estandarizado", "odds ratio",
                                                                  "odds ratio por"]]
                    st.dataframe(t.rename(columns={"label": "Variable"}), hide_index=True,
                                 use_container_width=True,
                                 column_config={"coef. estandarizado": st.column_config.NumberColumn(format="%+.3f"),
                                                "odds ratio": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Los coeficientes muestran asociación, no causalidad, y cada uno es el efecto de esa variable "
               "teniendo en cuenta las demás. Los odds ratio muy grandes del modelo B (absceso, conglomerado de "
               "asas) corresponden a hallazgos con dato en muy pocos pacientes: la dirección es razonable, pero el "
               "valor exacto es poco confiable.")


def tab_performance(card):
    origin = card["origen_metricas"]
    st.markdown("### Desempeño y limitaciones")
    if not origin.get("es_test", False):
        st.info(origin["descripcion"], icon=":material/science:")
    else:
        st.success(origin["descripcion"], icon=":material/verified:")
    c1, c2 = st.columns(2, gap="large")
    for col, m in zip((c1, c2), ("A", "B")):
        mc = card["modelos"][m]
        with col:
            with st.container(border=True):
                st.markdown(f'<span class="model-badge">{mc["nombre"]}</span>', unsafe_allow_html=True)
                st.caption(mc["descripcion"])
                tiles = [("AUC", f"{mc['auc']:.3f}"), ("Umbral", f"{mc['umbral'] * 100:.0f}%"),
                         ("Sensibilidad", f"{mc['sensibilidad'] * 100:.1f}%"),
                         ("Especificidad", f"{mc['especificidad'] * 100:.1f}%"), ("VPN", f"{mc['vpn'] * 100:.1f}%")]
                st.markdown('<div class="metric-grid">' + "".join(
                    f'<div class="metric-tile"><div class="k">{k}</div><div class="v">{v}</div></div>'
                    for k, v in tiles) + "</div>", unsafe_allow_html=True)
    st.caption("Sensibilidad: proporción de los pacientes operados que el modelo marcó como riesgo alto. "
               "Especificidad: proporción de los no operados marcados como riesgo bajo. VPN: entre los marcados "
               "como riesgo bajo, proporción que efectivamente no se operó.")

    comp = card["comparacion_alvarado"]
    with st.container(border=True):
        st.markdown('<div class="section-title">Comparación con el score de Alvarado</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-hint">{comp["descripcion"]}</div>', unsafe_allow_html=True)
        st.plotly_chart(alvarado_chart(comp), config=PLOTLY_CONFIG, use_container_width=True)
        fa = comp["falsas_alarmas"]
        alv = next(v for k, v in fa.items() if "Alvarado" in k)
        b = next(v for k, v in fa.items() if "B" in k)
        st.caption(f"Para detectar la misma cantidad de cirugías, el modelo B genera {b} falsas alarmas contra "
                   f"{alv} del Alvarado ({(1 - b / alv):.0%} menos).")

    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Uso previsto</div>', unsafe_allow_html=True)
            st.markdown("Apoyo para **priorizar la evaluación quirúrgica** de pacientes pediátricos con sospecha "
                        "de apendicitis que consultan por dolor abdominal.\n\n"
                        "**No reemplaza** el juicio clínico ni la reevaluación del paciente. La decisión "
                        "quirúrgica la toma siempre el equipo médico.")
    with c2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Limitaciones</div>', unsafe_allow_html=True)
            st.markdown(
                "- **Un solo centro.** Entrenado con datos de un único hospital (Regensburg, Alemania, 2016 a "
                "2021, 780 pacientes), sin validación externa.\n"
                "- **El resultado refleja una práctica.** El target es si el paciente se operó en ese hospital, "
                "no una verdad absoluta: allí muchas apendicitis se trataron sin cirugía.\n"
                "- **Menor sensibilidad en algunos grupos.** En pacientes de 14 años o más detectó alrededor del "
                "80% de las cirugías, y algo menos en mujeres que en varones.\n"
                "- **Un riesgo bajo no reemplaza la observación.** Las cirugías que el modelo no detecta suelen "
                "ser pacientes con pocos signos de inflamación al ingreso (PCR y leucocitos bajos, sin defensa).\n"
                "- **El modelo B depende de cómo se documenta la ecografía.** Muchos hallazgos se anotan solo "
                "cuando se observan; otro formato de informe puede cambiar el desempeño.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer-banner" role="note">{ICON_INFO}<span>{DISCLAIMER}</span></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="app-header">{HEADER_SVG}<div><h1>APPendice</h1>'
                '<div class="sub">Apoyo a la decisión quirúrgica en dolor abdominal pediátrico</div></div></div>',
                unsafe_allow_html=True)

    try:
        bundle = get_bundle()
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo preparar el modelo: {e}")
        st.stop()
    card = get_model_card()
    init_state()

    t1, t2, t3 = st.tabs(["Evaluación del paciente", "Cómo decide el modelo", "Desempeño y limitaciones"])
    with t1:
        tab_patient(bundle, card)
    with t2:
        tab_global(bundle)
    with t3:
        tab_performance(card)


main()
