"""Interactive panel of the study: one-day-ahead forecasts of respiratory admissions with calibrated uncertainty, and the
audit of the calibration. It only reads results/ and forecasts/ and fits no model.

Run from the root of the repository: streamlit run dashboard/app.py"""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, CLAY, INK, MUTED, GRID = "#2b6cb0", "#d97a1e", "#b64444", "#191919", "#5a5a5a", "#e6e6e6"
FIRST, LAST, EXAMPLE = date(2019, 4, 1), date(2022, 12, 31), date(2022, 5, 17)   # 90 days of history before FIRST
WATCH, ALERT = 0.3, 0.5
SCHEMES = ["Scaled window", "DtACI", "Quantile tracking", "ACI", "Rolling window", "ES-ACI", "Mondrian", "Static split"]
GROUPS = ["All days", "Cold days", "Hot days", "PM2.5 episodes", "NO2 episodes", "Other days"]
YEARS = ["2019", "2020", "2021", "2022"]
UG = "µg/m³"

# Every text of the panel, in English and in Portuguese.
TEXT = {
    "title": ("Early warning of respiratory admissions", "Alerta antecipado de internações respiratórias"),
    "subtitle": ("Daily admissions for respiratory diseases in São Paulo, Brazil (SIH/SUS, ICD-10 J00 to J99), forecast one day ahead with calibrated uncertainty. Retrospective demonstration, 2019 to 2022.",
                 "Internações diárias por doenças respiratórias em São Paulo (SIH/SUS, CID-10 J00 a J99), previstas com um dia de antecedência e incerteza calibrada. Demonstração retrospectiva, de 2019 a 2022."),
    "tab_day": ("Daily forecast", "Previsão do dia"), "tab_audit": ("Calibration audit", "Auditoria da calibração"), "tab_about": ("About", "Sobre"),
    "day": ("Forecast day", "Dia da previsão"), "prev": ("Previous day", "Dia anterior"), "next": ("Next day", "Próximo dia"),
    "window": ("History shown", "Histórico exibido"), "n_days": ("{n} days", "{n} dias"),
    "reveal": ("Show what was observed", "Mostrar o que foi observado"),
    "reveal_help": ("When off, the panel shows only what was known on the eve of the forecast day.", "Desligado, o painel mostra só o que se sabia na véspera do dia previsto."),
    "for_day": ("Forecast for {day}, with information up to {eve}.", "Previsão para {day}, com informação até {eve}."),
    "was": ("That day had **{n} admissions**, {where}.", "Esse dia teve **{n} internações**, {where}."),
    "k_expected": ("Expected admissions", "Internações esperadas"), "k_interval": ("90% interval, {lo} to {hi}", "intervalo de 90%, {lo} a {hi}"),
    "k_interval_help": ("Nine out of ten days should fall inside this interval.", "Nove em cada dez dias devem cair dentro deste intervalo."),
    "k_prob": ("Chance of high demand", "Chance de alta demanda"), "k_prob_sub": ("{status}, {n} or more", "{status}, {n} ou mais"),
    "k_prob_help": ("High demand means more admissions than the 90th percentile of the previous 365 days. Watch from 30% and alert from 50%.",
                    "Alta demanda quer dizer mais internações que o percentil 90 dos 365 dias anteriores. Atenção a partir de 30% e alerta a partir de 50%."),
    "alert": ("Alert", "Alerta"), "watch": ("Watch", "Atenção"), "none": ("No alert", "Sem alerta"), "mark_alert": ("▲ ",) * 2, "mark_watch": ("● ",) * 2, "mark_none": ("",) * 2,
    "k_exposure": ("Exposure on the eve", "Exposição na véspera"), "k_exposure_sub": ("{temp} °C, {pm} {pmv} " + UG,) * 2,
    "k_cov": ("90-day coverage", "Cobertura em 90 dias"), "k_cov_sub": ("target, 90%", "meta, 90%"),
    "k_cov_help": ("Share of the last 90 days in which the observed admissions fell inside the 90% interval.", "Parcela dos últimos 90 dias em que as internações observadas caíram dentro do intervalo de 90%."),
    "k_gain": ("90-day gain", "Ganho em 90 dias"), "k_gain_sub": ("WIS, against persistence", "WIS, contra persistência"),
    "k_gain_help": ("Reduction in the weighted interval score (WIS) over the last 90 days, against repeating the admissions of the same weekday of the previous week. The WIS rates the whole predictive distribution.",
                    "Redução do weighted interval score (WIS) nos últimos 90 dias, em relação a repetir as internações do mesmo dia da semana anterior. O WIS avalia toda a distribuição prevista."),
    "inside": ("inside the 90% interval", "dentro do intervalo de 90%"),
    "above": ("above the 90% interval", "acima do intervalo de 90%"), "below": ("below the 90% interval", "abaixo do intervalo de 90%"),
    "Cold days": ("Cold days", "Dias frios"), "Hot days": ("Hot days", "Dias quentes"), "PM2.5 episodes": ("PM₂.₅ episodes", "Episódios de PM₂,₅"),
    "NO2 episodes": ("NO₂ episodes", "Episódios de NO₂"), "Other days": ("Other days", "Demais dias"), "All days": ("All days", "Todos os dias"),
    "g0": ("No extreme", "Sem extremo"), "g1": ("Cold day", "Dia frio"), "g2": ("High PM₂.₅", "PM₂,₅ alto"), "g3": ("Hot day", "Dia quente"),
    "pm": ("PM₂.₅", "PM₂,₅"), "temp": ("Temperature", "Temperatura"),
    "c_series": ("Forecast, intervals and signals", "Previsão, intervalos e sinais"),
    "c_series_note": ("A signal is a day with more admissions than the upper limit of the 95% interval.", "Sinal é um dia com mais internações que o limite superior do intervalo de 95%."),
    "band90": ("90% interval", "Intervalo de 90%"), "band50": ("50% interval", "Intervalo de 50%"), "forecast": ("Forecast", "Previsão"), "observed": ("Observed", "Observado"),
    "threshold": ("High-demand threshold", "Limiar de alta demanda"), "signal": ("Signal", "Sinal"), "day_forecast": ("Forecast for the day", "Previsão para o dia"),
    "h_forecast": ("forecast, 90% interval {a} to {b}", "previstas, intervalo de 90% de {a} a {b}"), "h_observed": ("observed", "observadas"), "h_threshold": ("high-demand threshold", "limiar de alta demanda"),
    "h_signal": ("signal", "sinal"), "per_day": ("Admissions per day", "Internações por dia"),
    "c_prob": ("Probability of a high-demand day", "Probabilidade de dia de alta demanda"),
    "c_prob_note": ("Dashed lines, watch (30%) and alert (50%). Marks at the top, days that did have high demand.", "Linhas tracejadas, atenção (30%) e alerta (50%). Marcas no topo, dias que de fato tiveram alta demanda."),
    "h_prob": ("chance of high demand", "de chance de alta demanda"), "h_event": ("high-demand day", "dia de alta demanda"),
    "c_expo": ("Exposure", "Exposição"), "c_expo_note": ("Dashed lines, limits of the exposure groups.", "Linhas tracejadas, limites dos grupos de exposição."),
    "cold_l": ("cold, {v}", "frio, {v}"), "hot_l": ("hot, {v}", "quente, {v}"), "pm_l": ("episode, {v}", "episódio, {v}"),
    "c_cov": ("Coverage by exposure, last {n} days", "Cobertura por exposição, últimos {n} dias"),
    "c_cov_note": ("Share of days inside the 90% interval. In brackets, number of days.", "Parcela dos dias dentro do intervalo de 90%. Entre parênteses, número de dias."),
    "target": ("target, {v}", "meta, {v}"),
    "c_shap": ("Weight of each exposure in the environmental layer", "Peso de cada exposição na camada ambiental"),
    "c_shap_note": ("Mean absolute SHAP value, in admissions per day, of an auxiliary model fitted to the whole series (2017 to 2022). It is the same for every day.",
                    "Valor SHAP absoluto médio, em internações por dia, de um modelo auxiliar ajustado a toda a série (2017 a 2022). É o mesmo para todos os dias."),
    "h_shap": ("admissions per day", "internações por dia"),
    "TEMPMED": ("Temperature", "Temperatura"), "PM2_5": ("PM₂.₅", "PM₂,₅"), "NO2": ("NO₂",) * 2, "CO": ("CO",) * 2, "PRECIPIT": ("Precipitation", "Precipitação"), "O3": ("O₃",) * 2,
    "table": ("Data of the charts", "Dados dos gráficos"), "date": ("Date", "Data"), "lower": ("Lower limit, 90%", "Limite inferior, 90%"), "upper": ("Upper limit, 90%", "Limite superior, 90%"),
    "prob_pct": ("High demand, %", "Alta demanda, %"), "regime": ("Exposure group", "Grupo de exposição"), "yes_signal": ("Signal", "Sinal"),
    "audit_intro": ("An interval can be right on average and still fail on the days that matter most. This tab checks whether each calibration scheme keeps its promise by exposure and by year.",
                    "Um intervalo pode acertar na média e mesmo assim falhar nos dias que mais importam. Esta aba confere se cada esquema de calibração cumpre o prometido por exposição e por ano."),
    "source": ("Forecasts", "Previsões"), "archived": ("Same-day exposure (main analysis)", "Exposição do próprio dia (análise principal)"), "exante": ("Exposure up to the eve (ex-ante)", "Exposição até a véspera (ex-ante)"),
    "level": ("Nominal level", "Nível nominal"), "scheme": ("Scheme", "Esquema"), "versus": ("Compared with", "Comparado com"),
    "Static split": ("Static split", "Estático"), "Rolling window": ("Rolling window", "Janela móvel"), "ACI": ("ACI",) * 2, "DtACI": ("DtACI",) * 2, "Quantile tracking": ("Quantile tracking",) * 2,
    "Mondrian": ("Mondrian",) * 2, "ES-ACI": ("ES-ACI",) * 2, "Scaled window": ("Scaled window", "Janela escalada"),
    "reading": ("Coverage on cold days is {ca} with {a} and {cb} with {b}. The interval score is {ia} and {ib}, and lower is better.",
                "A cobertura nos dias frios é de {ca} com {a} e {cb} com {b}. O interval score é de {ia} e {ib}, e menor é melhor."),
    "c_audit": ("Coverage by exposure and by year", "Cobertura por exposição e por ano"),
    "c_audit_note": ("Dots, observed coverage. Lines, 95% confidence interval from a block bootstrap.", "Pontos, cobertura observada. Linhas, intervalo de confiança de 95% por bootstrap em blocos."),
    "c_trail": ("Coverage over the previous 90 days, nominal 90%", "Cobertura nos 90 dias anteriores, nível de 90%"),
    "c_trail_note": ("Always shown for the 90% level.", "Sempre mostrada para o nível de 90%."),
    "c_table": ("All eight schemes, from the lowest to the highest interval score", "Os oito esquemas, do menor para o maior interval score"),
    "c_table_note": ("Coverage in %, by exposure and in the worst 90-day window. Width in admissions per day.", "Cobertura em %, por exposição e na pior janela de 90 dias. Largura em internações por dia."),
    "s_All days": ("All days", "Todos"), "s_Cold days": ("Cold", "Frios"), "s_Hot days": ("Hot", "Quentes"), "s_PM2.5 episodes": ("PM₂.₅", "PM₂,₅"), "s_NO2 episodes": ("NO₂",) * 2, "s_Other days": ("Other", "Demais"),
    "width": ("Mean width", "Largura média"), "is": ("Interval score",) * 2, "min90": ("Worst 90 days", "Piores 90 dias"), "cov_h": ("coverage", "de cobertura"),
}
ABOUT = ("""
**What this panel shows.** Forecasts of hospital admissions for respiratory diseases in the municipality of São Paulo, made one day ahead, with intervals and the chance of a high-demand day. The audit tab checks whether the intervals keep the promised coverage. The forecast of each day uses only what was known on the eve, that is, admissions, pollution and weather up to the previous day.

**How the interval is built.** The absolute errors of the previous 365 days are divided by the error level of their time, a weighted mean of past errors that favours the last four weeks. The quantile of these scaled errors is multiplied by the current error level. The interval gets wider after large errors and narrower in calm periods.

**Exposure groups.** Cold days have a mean temperature up to {T_lo} °C and hot days from {T_hi} °C. PM₂.₅ episodes have a daily value from {PM_hi} µg/m³ and NO₂ episodes from {NO2_hi} µg/m³. These limits are the 10th and 90th percentiles of 2017 and 2018, fixed before the evaluation period.

**Limits.** This is a retrospective demonstration and does not replace surveillance in real time. It assumes that the admissions of each day are known on the next day, while SIH/SUS consolidates its records with delay. It covers one city and only admissions paid by the public system. The forecasts describe association, not cause.

**Data.** Admissions from SIH/SUS (through PCDaS/Fiocruz), air quality from CETESB and weather from INMET. The code and the data are in the repository of this panel.
""", """
**O que este painel mostra.** Previsões de internações por doenças respiratórias no município de São Paulo, feitas com um dia de antecedência, com intervalos e a chance de um dia de alta demanda. A aba de auditoria confere se os intervalos cumprem a cobertura prometida. A previsão de cada dia usa só o que se sabia na véspera, ou seja, internações, poluição e clima até o dia anterior.

**Como o intervalo é feito.** Os erros absolutos dos 365 dias anteriores são divididos pelo nível de erro da época de cada um, uma média ponderada dos erros passados que dá mais peso às últimas quatro semanas. O quantil desses erros escalados é multiplicado pelo nível de erro atual. O intervalo abre depois de erros grandes e fecha em períodos calmos.

**Grupos de exposição.** Dias frios têm temperatura média de até {T_lo} °C e dias quentes, a partir de {T_hi} °C. Episódios de PM₂,₅ têm valor diário a partir de {PM_hi} µg/m³ e os de NO₂, a partir de {NO2_hi} µg/m³. Esses limites são os percentis 10 e 90 de 2017 e 2018, fixados antes do período de avaliação.

**Limites.** Esta é uma demonstração retrospectiva e não substitui a vigilância em tempo real. Ela supõe que as internações de cada dia são conhecidas no dia seguinte, e o SIH/SUS consolida os registros com atraso. Cobre uma cidade e só as internações pagas pelo SUS. As previsões descrevem associação, não causa.

**Dados.** Internações do SIH/SUS (pela PCDaS/Fiocruz), qualidade do ar da CETESB e clima do INMET. O código e os dados estão no repositório deste painel.
""")


# ---------------------------------------------------------------- data
@st.cache_data
def read_daily(source: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / source / "daily_outputs.csv", parse_dates=["date"]).set_index("date")


@st.cache_data
def read_json(source: str, name: str):
    return json.loads((ROOT / "results" / source / name).read_text(encoding="utf-8"))


@st.cache_data
def read_trailing(source: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / source / "trailing_coverage_90d.csv", parse_dates=["date"]).set_index("date")


@st.cache_data
def read_shap() -> pd.DataFrame:
    return pd.read_csv(ROOT / "forecasts" / "shap_environmental_layer.csv").sort_values("mean_abs_shap", ascending=False).head(6)


def day_summary(d: pd.DataFrame, day: pd.Timestamp) -> dict:
    """Everything the panel states about one forecast day. Only rows before `day` enter the performance figures."""
    eve = day - pd.Timedelta(days=1)
    f, e = d.loc[day], d.loc[eve]
    w90, w365 = d.loc[day - pd.Timedelta(days=90):eve], d.loc[day - pd.Timedelta(days=365):eve]
    inside = lambda q: q["y"].between(q["L90"], q["U90"])
    return {"yhat": f["yhat"], "L90": f["L90"], "U90": f["U90"], "p": f["p_hybrid"], "tau": f["tau"], "need": int(np.floor(f["tau"])) + 1,
            "status": "alert" if f["p_hybrid"] >= ALERT else "watch" if f["p_hybrid"] >= WATCH else "none",
            "T_eve": e["TEMPMED"], "PM_eve": e["PM2_5"], "regime_eve": int(f["cal_group"]), "observed": f["y"], "event": int(f["event"]),
            "where": "above" if f["y"] > f["U90"] else "below" if f["y"] < f["L90"] else "inside",
            "cov90": inside(w90).mean(), "gain": 1 - w90["WIS_hybrid"].mean() / w90["WIS_weekly"].mean(), "n365": len(w365),
            "by_group": {g: (inside(w365)[w365["group"] == g].mean(), int((w365["group"] == g).sum())) for g in (1, 3, 2, 0)}}


# ---------------------------------------------------------------- text and chart helpers
def t(key: str, **kw) -> str:
    return TEXT[key][PT].format(**kw)


def num(v: float, dec: int = 0) -> str:
    s = f"{v:,.{dec}f}"
    return s.translate(str.maketrans(",.", ".,")) if PT else s


def pct(v: float, dec: int = 0) -> str:
    return num(100 * v, dec) + "%"


def chance(p: float) -> str:
    return "<1%" if p < 0.005 else pct(p)


def day_text(d) -> str:
    return f"{d:%d/%m/%Y}" if PT else f"{d.day} {d:%b %Y}"


def rgba(color: str, a: float) -> str:
    return "rgba({},{},{},{})".format(*(int(color[i:i + 2], 16) for i in (1, 3, 5)), a)


def finish(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(**{"height": height, "margin": dict(l=4, r=4, t=8, b=4), "separators": ",." if PT else ".,", "hovermode": "x unified",
                         "legend": dict(orientation="h", y=1.0, yanchor="bottom", x=0, title=None, traceorder="normal"), "hoverlabel": dict(namelength=0), **kw})
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def time_axis(fig: go.Figure, start, end, days: int, **kw):
    fig.update_xaxes(range=[start, end], showgrid=False, dtick="M2" if days > 200 else "M1", tickformat="%m/%Y" if PT else "%b %Y", hoverformat="%d/%m/%Y" if PT else "%-d %b %Y", **kw)


def reference(fig: go.Figure, x, y, label: str, side: str = "right", **kw):
    """Dashed reference line, drawn before the data and named at one end, outside the plot area."""
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=MUTED, width=1.5, dash="6px,4px"), hoverinfo="skip", showlegend=False, **kw)
    where = dict(x=x[1], y=y[1], xanchor="left", yanchor="middle", xshift=6) if side == "right" else dict(x=x[1], y=y[1], xanchor="center", yanchor="bottom")
    fig.add_annotation(text=label, showarrow=False, font=dict(size=12, color=MUTED), **where, **kw)


def show(fig: go.Figure, key: str, alt: str):
    st.plotly_chart(fig, key=key, alt=alt, config={"displayModeBar": False})


def heading(title: str, note: str):
    st.markdown(f"**{title}**")
    st.caption(note)


# ---------------------------------------------------------------- charts of the daily tab
def series_chart(d, day, days, reveal):
    h, f = d.loc[day - pd.Timedelta(days=days):day - pd.Timedelta(days=1)], d.loc[day]
    fig = go.Figure()
    for p, a in ((90, 0.15), (50, 0.30)):
        fig.add_scatter(x=h.index, y=h[f"U{p}"], mode="lines", line_width=0, hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=h.index, y=h[f"L{p}"], mode="lines", line_width=0, fill="tonexty", fillcolor=rgba(BLUE, a), hoverinfo="skip", name=t(f"band{p}"), legendrank=1005 - p // 50)
    hover = "<b>%{y:.0f}</b> " + t("h_forecast", a="%{customdata[0]:.0f}", b="%{customdata[1]:.0f}") + "<extra></extra>"
    fig.add_scatter(x=h.index, y=h["yhat"], mode="lines", line=dict(color=BLUE, width=2), name=t("forecast"), legendrank=1002, customdata=h[["L90", "U90"]], hovertemplate=hover)
    fig.add_scatter(x=h.index, y=h["tau"], mode="lines", line=dict(color=MUTED, width=1.5, dash="6px,4px"), name=t("threshold"), legendrank=1006, hovertemplate="<b>%{y:.0f}</b> " + t("h_threshold") + "<extra></extra>")
    size = 5 if days > 200 else 7
    fig.add_scatter(x=h.index, y=h["y"], mode="markers", marker=dict(color=INK, size=size, line=dict(color="white", width=1)), name=t("observed"), legendrank=1001, hovertemplate="<b>%{y:.0f}</b> " + t("h_observed") + "<extra></extra>")
    s = d.loc[h.index[0]:day] if reveal else h
    s = s[s["signal"] == 1]
    fig.add_scatter(x=s.index, y=s["y"] + 10, mode="markers", marker=dict(color=CLAY, size=9, symbol="triangle-down"), name=t("signal"), legendrank=1007, hovertemplate="<b>" + t("h_signal") + "</b><extra></extra>")
    for lo, hi, w, a in (("L90", "U90", 2, 0.55), ("L50", "U50", 6, 1)):
        fig.add_scatter(x=[day, day], y=[f[lo], f[hi]], mode="lines", line=dict(color=rgba(BLUE, a), width=w), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[day], y=[f["yhat"]], mode="markers", marker=dict(color=BLUE, size=13, line=dict(color="white", width=2)), name=t("day_forecast"), legendrank=1000, customdata=[[f["L90"], f["U90"]]], hovertemplate=hover)
    if reveal:
        fig.add_scatter(x=[day], y=[f["y"]], mode="markers", marker=dict(color=INK, size=11, line=dict(color="white", width=2)), showlegend=False, hovertemplate="<b>%{y:.0f}</b> " + t("h_observed") + "<extra></extra>")
    time_axis(fig, h.index[0] - pd.Timedelta(days=1), day + pd.Timedelta(days=max(2, days // 40)), days)
    return finish(fig, 400, yaxis=dict(title=t("per_day"), rangemode="tozero"))


def probability_chart(d, day, days, reveal):
    h, f = d.loc[day - pd.Timedelta(days=days):day - pd.Timedelta(days=1)], d.loc[day]
    fig, hover, w = go.Figure(), "<b>%{y:.0%}</b> " + t("h_prob") + "<extra></extra>", 0.85 * 86_400_000
    fig.add_bar(x=h.index, y=h["p_hybrid"], width=w, marker=dict(color=rgba(BLUE, 0.45)), hovertemplate=hover)
    fig.add_bar(x=[day], y=[f["p_hybrid"]], width=max(w, days / 90 * w), marker=dict(color=BLUE), hovertemplate=hover)
    fig.add_annotation(x=day, y=f["p_hybrid"], text=f"<b>{chance(f['p_hybrid']).replace('<', '&lt;')}</b>", showarrow=False, yanchor="bottom", xanchor="right", font=dict(size=13, color=INK))
    e = d.loc[h.index[0]:day] if reveal else h
    e = e[e["event"] == 1]
    fig.add_scatter(x=e.index, y=np.full(len(e), 1.05), mode="markers", marker=dict(symbol="line-ns", size=9, line=dict(color=INK, width=1.5)), hovertemplate="<b>" + t("h_event") + "</b><extra></extra>")
    start, end = h.index[0] - pd.Timedelta(days=1), day + pd.Timedelta(days=max(2, days // 25))
    reference(fig, [start, end], [WATCH] * 2, t("watch").lower()); reference(fig, [start, end], [ALERT] * 2, t("alert").lower())
    time_axis(fig, start, end, days)
    return finish(fig, 320, showlegend=False, barmode="overlay", margin=dict(l=4, r=64, t=8, b=4), yaxis=dict(range=[0, 1.12], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%"))


def exposure_chart(d, day, days, reveal, th):
    e = d.loc[day - pd.Timedelta(days=days):day if reveal else day - pd.Timedelta(days=1)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, subplot_titles=[f"{t('temp')}, °C", f"{t('pm')}, {UG}"])
    start, end = e.index[0] - pd.Timedelta(days=1), day + pd.Timedelta(days=max(2, days // 25))
    for r, v, name in ((1, th["T_lo"], "cold_l"), (1, th["T_hi"], "hot_l"), (2, th["PM_hi"], "pm_l")):
        reference(fig, [start, end], [v, v], t(name, v=num(v, 1)), row=r, col=1)
    for r, (c, color, unit) in enumerate((("TEMPMED", BLUE, "°C"), ("PM2_5", ORANGE, UG)), 1):
        fig.add_scatter(x=e.index, y=e[c], mode="lines", line=dict(color=color, width=2), row=r, col=1, hovertemplate="<b>%{y:.1f}</b> " + unit + "<extra></extra>")
        fig.add_scatter(x=e.index[-1:], y=e[c].iloc[-1:], mode="markers", marker=dict(color=color, size=9, line=dict(color="white", width=2)), hoverinfo="skip", row=r, col=1)
    for a in fig.layout.annotations[:2]: a.update(x=0, xanchor="left", font=dict(size=13, color=INK))
    time_axis(fig, start, end, days)
    fig.update_yaxes(range=[min(10, e["TEMPMED"].min() - 1), max(29, e["TEMPMED"].max() + 2)], row=1, col=1)
    fig.update_yaxes(range=[0, max(38, e["PM2_5"].max() + 4)], row=2, col=1)
    return finish(fig, 320, showlegend=False, margin=dict(l=4, r=96, t=26, b=4))


def coverage_chart(k):
    names = {1: "Cold days", 3: "Hot days", 2: "PM2.5 episodes", 0: "Other days"}
    rows = [(f"{t(names[g])} ({n})", c) for g, (c, n) in k["by_group"].items() if n]
    y, x, fig = [-i for i in range(len(rows))], [c for _, c in rows], go.Figure()
    reference(fig, [0.9, 0.9], [y[-1] - 0.5, 0.5], t("target", v="90%"), "top")
    fig.add_scatter(x=x, y=y, mode="markers+text", marker=dict(color=BLUE, size=13, line=dict(color="white", width=2)), text=[f"  {pct(c)}" for c in x], textposition="middle right",
                    textfont=dict(size=13, color=INK), cliponaxis=False, customdata=[n for n, _ in rows], hovertemplate="%{customdata}<br><b>%{x:.1%}</b> " + t("cov_h") + "<extra></extra>")
    return finish(fig, 300, showlegend=False, hovermode="closest", margin=dict(l=4, r=44, t=24, b=4), yaxis=dict(tickvals=y, ticktext=[n for n, _ in rows], range=[y[-1] - 0.5, 0.5]),
                  xaxis=dict(range=[min(0.5, min(x) - 0.05), 1.02], tickformat=".0%", gridcolor=GRID))


def shap_chart():
    s = read_shap().iloc[::-1]
    fig = go.Figure(go.Bar(x=s["mean_abs_shap"], y=[t(v) for v in s["Variavel"]], orientation="h", marker=dict(color=BLUE, cornerradius=4), width=0.55, text=[num(v, 2) for v in s["mean_abs_shap"]],
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}<br><b>%{x:.2f}</b> " + t("h_shap") + "<extra></extra>"))
    return finish(fig, 300, showlegend=False, hovermode="closest", margin=dict(l=4, r=36, t=24, b=4), xaxis=dict(gridcolor=GRID, rangemode="tozero"), yaxis=dict(showgrid=False))


# ---------------------------------------------------------------- charts of the audit tab
def audit_chart(rows, a, b, level):
    y = {g: -i for i, g in enumerate(GROUPS)} | {g: -i - len(GROUPS) - 0.6 for i, g in enumerate(YEARS)}
    names = [t(g) if g in TEXT else g for g in y]
    fig, low = go.Figure(), 1.0
    reference(fig, [level, level], [min(y.values()) - 0.6, 0.7], t("target", v=pct(level)), "top")
    for s, color, off in ((a, BLUE, 0.17), (b, ORANGE, -0.17)):
        r = rows[s]
        x = [r["coverage"] if g == "All days" else r[f"cov_{g}"] for g in y]
        ci = [r[f"ci_{g}"] for g in y]
        low = min(low, min(c[0] for c in ci))
        fig.add_scatter(x=x, y=[v + off for v in y.values()], mode="markers", name=t(s), marker=dict(color=color, size=11, line=dict(color="white", width=1.5)),
                        error_x=dict(type="data", symmetric=False, array=[c[1] - v for c, v in zip(ci, x)], arrayminus=[v - c[0] for c, v in zip(ci, x)], color=color, thickness=2, width=0),
                        customdata=[[n, c[0], c[1]] for n, c in zip(names, ci)], hovertemplate="%{customdata[0]}, " + t(s) + "<br><b>%{x:.1%}</b> (%{customdata[1]:.1%} – %{customdata[2]:.1%})<extra></extra>")
    return finish(fig, 460, hovermode="closest", yaxis=dict(tickvals=list(y.values()), ticktext=names, showgrid=False, range=[min(y.values()) - 0.6, 1.5]),
                  xaxis=dict(range=[min(0.7, low - 0.02), 1.005], tickformat=".0%", gridcolor=GRID))


def trailing_chart(source, a, b):
    d = read_trailing(source).dropna()
    fig = go.Figure()
    reference(fig, [d.index[0], d.index[-1]], [0.9, 0.9], t("target", v="90%"))
    for s, color in ((a, BLUE), (b, ORANGE)):
        fig.add_scatter(x=d.index, y=d[s], mode="lines", line=dict(color=color, width=2), name=t(s), hovertemplate="<b>%{y:.0%}</b> " + t(s) + "<extra></extra>")
    time_axis(fig, d.index[0], d.index[-1], 365)
    fig.update_xaxes(dtick="M6")
    return finish(fig, 460, margin=dict(l=4, r=80, t=8, b=4), yaxis=dict(range=[min(0.65, d[[a, b]].min().min() - 0.02), 1.01], tickformat=".0%"))


# ---------------------------------------------------------------- page (the address keeps the language and the day, as in ?lang=PT&day=2022-05-18)
st.set_page_config(page_title="Respiratory admissions, São Paulo", page_icon=":material/monitor_heart:", layout="wide")
PT = 0
top, language = st.columns([9, 1], vertical_alignment="center")
with language:
    PT = int(st.segmented_control("Language", ["EN", "PT"], default="EN", required=True, key="lang", bind="query-params", label_visibility="collapsed") == "PT")
with top:
    st.header(t("title"), anchor=False)
st.markdown(t("subtitle"))
tab_day, tab_audit, tab_about = st.tabs([f":material/today: {t('tab_day')}", f":material/fact_check: {t('tab_audit')}", f":material/info: {t('tab_about')}"])


def move(days: int):
    st.session_state.day = min(max((st.session_state.day or EXAMPLE) + timedelta(days=days), FIRST), LAST)


with tab_day:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        chosen = st.date_input(t("day"), value=EXAMPLE, min_value=FIRST, max_value=LAST, format="DD/MM/YYYY", key="day", bind="query-params", width=170) or EXAMPLE
        st.button(t("prev"), icon=":material/chevron_left:", on_click=move, args=(-1,), disabled=chosen <= FIRST)
        st.button(t("next"), icon=":material/chevron_right:", on_click=move, args=(1,), disabled=chosen >= LAST)
        days = st.segmented_control(t("window"), [60, 120, 365], default=120, required=True, format_func=lambda n: t("n_days", n=n), key="window")
        reveal = st.toggle(t("reveal"), key="reveal", help=t("reveal_help"))
    daily, limits, day = read_daily("exante"), read_json("exante", "summary.json")["thresholds"], pd.Timestamp(chosen)
    days = min(days, (day - daily.index[0]).days)
    k = day_summary(daily, day)
    st.markdown(t("for_day", day=day_text(day), eve=day_text(day - pd.Timedelta(days=1))) + (" " + t("was", n=num(k["observed"]), where=t(k["where"])) if reveal else ""))
    with st.container(horizontal=True):
        plain = dict(border=True, delta_color="off", delta_arrow="off")
        st.metric(t("k_expected"), num(k["yhat"]), t("k_interval", lo=num(k["L90"]), hi=num(k["U90"])), help=t("k_interval_help"), **plain)
        st.metric(t("k_prob"), chance(k["p"]), t(f"mark_{k['status']}") + t("k_prob_sub", status=t(k["status"]), n=k["need"]), help=t("k_prob_help"), border=True, delta_arrow="off",
                  delta_color={"alert": "red", "watch": "orange", "none": "gray"}[k["status"]])
        st.metric(t("k_exposure"), t(f"g{k['regime_eve']}"), t("k_exposure_sub", temp=num(k["T_eve"], 1), pm=t("pm"), pmv=num(k["PM_eve"], 1)), **plain)
        st.metric(t("k_cov"), pct(k["cov90"]), t("k_cov_sub"), help=t("k_cov_help"), **plain)
        st.metric(t("k_gain"), pct(k["gain"]), t("k_gain_sub"), help=t("k_gain_help"), **plain)
    with st.container(border=True):
        heading(t("c_series"), t("c_series_note"))
        show(series_chart(daily, day, days, reveal), "series", t("c_series"))
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        heading(t("c_prob"), t("c_prob_note")); show(probability_chart(daily, day, days, reveal), "prob", t("c_prob"))
    with right, st.container(border=True, height="stretch"):
        heading(t("c_expo"), t("c_expo_note")); show(exposure_chart(daily, day, days, reveal, limits), "expo", t("c_expo"))
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        heading(t("c_cov", n=k["n365"]), t("c_cov_note")); show(coverage_chart(k), "cov", t("c_cov", n=k["n365"]))
    with right, st.container(border=True, height="stretch"):
        heading(t("c_shap"), t("c_shap_note")); show(shap_chart(), "shap", t("c_shap"))
    with st.expander(t("table"), icon=":material/table:"):
        q = daily.loc[day - pd.Timedelta(days=days):day].iloc[::-1].copy()
        if not reveal:
            q.loc[day, ["y", "signal", "TEMPMED", "PM2_5", "group"]] = np.nan
        q = pd.DataFrame({t("date"): q.index.date, t("observed"): q["y"].values, t("forecast"): q["yhat"].round(1).values, t("lower"): q["L90"].round(1).values, t("upper"): q["U90"].round(1).values,
                                   t("prob_pct"): (100 * q["p_hybrid"]).round(1).values, t("threshold"): q["tau"].round(1).values, f"{t('temp')}, °C": q["TEMPMED"].round(1).values, f"{t('pm')}, {UG}": q["PM2_5"].round(1).values,
                                   t("regime"): [t(f"g{int(g)}") if g == g else None for g in q["group"]], t("yes_signal"): (q["signal"] == 1).values})
        number = {c: st.column_config.NumberColumn(format="localized") for c in q.select_dtypes("number").columns}
        st.dataframe(q, hide_index=True, placeholder="", column_config={t("date"): st.column_config.DateColumn(format="DD/MM/YYYY"), **number})

with tab_audit:
    st.markdown(t("audit_intro"))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        source = st.selectbox(t("source"), ["archived", "exante"], format_func=t, key="source", width=360)
        level = st.segmented_control(t("level"), [0.8, 0.9, 0.95], default=0.9, required=True, format_func=pct, key="level")
        first = st.selectbox(t("scheme"), SCHEMES, format_func=t, key="first", width=190)
        second = st.selectbox(t("versus"), [s for s in SCHEMES if s != first], index=4, format_func=t, key="second", width=190)
    table = {r["scheme"]: r for r in read_json(source, "schemes.json") if r["level"] == level}
    r1, r2 = table[first], table[second]
    st.markdown(t("reading", a=t(first), b=t(second), ca=pct(r1["cov_Cold days"], 1), cb=pct(r2["cov_Cold days"], 1), ia=num(r1["IS"], 1), ib=num(r2["IS"], 1)))
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        heading(t("c_audit"), t("c_audit_note")); show(audit_chart(table, first, second, level), "audit", t("c_audit"))
    with right, st.container(border=True, height="stretch"):
        heading(t("c_trail"), t("c_trail_note")); show(trailing_chart(source, first, second), "trail", t("c_trail"))
    with st.container(border=True):
        heading(t("c_table"), t("c_table_note"))
        rows = sorted(table.values(), key=lambda r: r["IS"])
        cov = lambda c: [num(100 * r[c], 1) for r in rows]
        q = pd.DataFrame({t("scheme"): [t(r["scheme"]) for r in rows], t("s_All days"): cov("coverage"), **{t(f"s_{g}"): cov(f"cov_{g}") for g in GROUPS[1:]}, t("min90"): cov("min_trailing90"),
                          t("width"): [num(r["width"], 1) for r in rows], t("is"): [num(r["IS"], 1) for r in rows]})
        st.dataframe(q, hide_index=True, column_config={c: st.column_config.TextColumn(alignment="right") for c in q.columns[1:]})

with tab_about:
    st.markdown(ABOUT[PT].format(**{n: num(v, 1) for n, v in limits.items()}))
