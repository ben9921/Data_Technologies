"""Dashboard: Entwicklung der Feinstaubbelastung (PM2.5) in Peking 2010–2014.

Start (im Ordner dashboard_gesundheit): uv run streamlit run app.py   (beenden mit Strg+C)
Zielgruppe: Gesundheitsbehörde · Typ: strategisch · Leitfrage: Wird die Luft über die Jahre besser?
Layout (DataCamp F1, F2, F4): KPIs oben, wichtigstes Diagramm oben links, Filter in der Seitenleiste.
Regeln: .claude/skills/dataviz_rules.md
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- Config ------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent.parent / "gruppe3_beijing_pm25.csv"  # shared with dashboard 1
PM = "pm25_ugm3"
PM_LABEL = "PM2.5 (µg/m³)"

# Data validity rules of the Chinese standard GB 3095-2012 (table 4)
MIN_HOURS = 20       # a daily mean needs at least 20 measured hours
MIN_DAYS_MONTH = 27  # a month needs at least 27 valid days (February: 25)
MIN_DAYS_FEB = 25
MIN_DAYS_YEAR = 324  # an annual mean needs at least 324 valid days

DAILY_LIMITS = {
    "China-Grenzwert (75 µg/m³)": 75,   # GB 3095-2012, Grade II, 24-h mean
    "WHO-Richtwert (15 µg/m³)": 15,     # WHO Air Quality Guidelines 2021, 24-h mean
}
CHINA_ANNUAL, WHO_ANNUAL = 35, 5  # annual mean limits (µg/m³), same sources
SMOG_LEVEL = 150  # from here on China's AQI calls the air "heavily polluted"

# Chinese air quality levels for PM2.5 daily means (HJ 633-2012).
# Diverging scale around the China limit (C1): colors get stronger away from 75 µg/m³ in both directions
LEVELS = [
    (0, 35, "gut (≤ 35)", "#2C6FAF"),
    (35, 75, "mäßig (35–75)", "#A6C8E4"),
    (75, 115, "leicht verschmutzt (75–115)", "#FDD49E"),
    (115, 150, "mäßig verschmutzt (115–150)", "#FC8D59"),
    (150, 250, "stark verschmutzt (150–250)", "#D7301F"),
    (250, float("inf"), "sehr stark verschmutzt (> 250)", "#7F0000"),
]
LEVEL_NAMES = [name for *_, name, _ in LEVELS]
LEVEL_COLORS = {name: color for *_, name, color in LEVELS}

# Meteorological seasons; December belongs to the winter of the following year
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Frühling", 4: "Frühling", 5: "Frühling",
           6: "Sommer", 7: "Sommer", 8: "Sommer", 9: "Herbst", 10: "Herbst", 11: "Herbst"}
# Same season = same color and symbol in every chart (C6, C7, G5); Okabe-Ito colors are colorblind-safe
SEASON_COLORS = {"Winter": "#0072B2", "Frühling": "#009E73", "Sommer": "#E69F00", "Herbst": "#D55E00"}
SEASON_SYMBOLS = {"Winter": "circle", "Frühling": "square", "Sommer": "diamond", "Herbst": "triangle-up"}
MONTHS = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
MONTH_NAMES = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
               "Oktober", "November", "Dezember"]

ACCENT = "#1F4E79"       # main data color = theme accent
MUTED = "#9DB3CC"        # incomplete years
LIMIT_COLOR = "#C0392B"  # limit lines always in the same red
DATA_STATUS_COLORS = {"vollständig": ACCENT, "unvollständig": MUTED}
T_CRIT_95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31}  # t-distribution
# Four season trends are tested together -> Bonferroni: alpha = 0.05 / 4 (two-sided t quantile 0.99375)
T_CRIT_BONF4 = {1: 50.92, 2: 8.86, 3: 5.39, 4: 4.31, 5: 3.81, 6: 3.52, 7: 3.34, 8: 3.21}
# -----------------------------------------------------------------------------------

st.set_page_config(page_title="PM2.5-Entwicklung Peking", layout="wide")


@st.cache_data
def load_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hourly values -> daily means and month coverage (in memory only, the CSV is not changed)."""
    hourly = pd.read_csv(path, parse_dates=["datetime"])
    s = hourly[PM]

    # Data quality facts for the info box (computed, not typed in)
    missing = s.isna()
    gap_id = (missing != missing.shift()).cumsum()[missing]
    # Are hours missing at random? Value next to each gap (mean of the hour before and after),
    # counted once per gap, so long gaps do not get more weight than short ones
    around_gaps = ((s.ffill() + s.bfill()) / 2)[missing].groupby(gap_id).first()
    runs = hourly[missing].groupby(gap_id)["datetime"].agg(["first", "size"])
    longest = runs.loc[runs["size"].idxmax()]
    missing_by_year = hourly[missing].groupby(hourly["datetime"].dt.year).size()
    hours_per_day = hourly.set_index("datetime")[PM].resample("D").count()
    quality = {
        "hours": len(hourly), "missing": int(missing.sum()), "missing_pct": missing.mean() * 100,
        "around": around_gaps.median(), "overall": s.median(), "gaps": len(runs),
        "missing_by_year": missing_by_year.to_dict(),
        "gap_hours": int(longest["size"]), "gap_start": longest["first"],
        "days": len(hours_per_day), "days_none": int((hours_per_day == 0).sum()),
        "days_partial": int(((hours_per_day > 0) & (hours_per_day < MIN_HOURS)).sum()),
        "zeros": int((s == 0).sum()), "max": s.max(), "max_time": hourly.loc[s.idxmax(), "datetime"],
    }

    daily =hourly.set_index("datetime")[PM].resample("D").agg(["mean", "count"]).reset_index()
    daily = daily.rename(columns={"datetime": "Datum", "mean": PM, "count": "Messstunden"})
    daily["Jahr"] = daily["Datum"].dt.year
    daily["Monat"] = daily["Datum"].dt.month
    daily["Jahreszeit"] = daily["Monat"].map(SEASONS)
    daily["Saisonjahr"] = np.where(daily["Monat"] == 12, daily["Jahr"] + 1, daily["Jahr"])
    daily["gültig"] = daily["Messstunden"] >= MIN_HOURS
    bins = [lo for lo, *_ in LEVELS] + [LEVELS[-1][1]]
    daily["Stufe"] = pd.cut(daily[PM], bins=bins, labels=LEVEL_NAMES, include_lowest=True)

    # One row per calendar month: enough valid days according to the standard?
    months = daily.groupby(["Jahr", "Monat"]).agg(
        gültige_Tage=("gültig", "sum"), Saisonjahr=("Saisonjahr", "first"),
        Jahreszeit=("Jahreszeit", "first")).reset_index()
    months["Mindesttage"] = np.where(months["Monat"] == 2, MIN_DAYS_FEB, MIN_DAYS_MONTH)
    months["ok"] = months["gültige_Tage"] >= months["Mindesttage"]
    return daily, months, quality


def trend(df: pd.DataFrame, x: str, y: str, t_crit: dict = T_CRIT_95) -> dict | None:
    """Linear trend with 95 % interval; significant if the interval excludes 0.

    Uses only complete years if the sidebar option ONLY_COMPLETE is set.
    """
    if ONLY_COMPLETE:
        df = df[df["Datenlage"] == "vollständig"]
    if len(df) < 3:
        return None
    x, y = df[x].to_numpy(float), df[y].to_numpy(float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    se = np.sqrt((resid ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    half = t_crit[len(x) - 2] * se
    s_res = np.sqrt((resid ** 2).sum() / (len(x) - 2))
    return {"slope": slope, "intercept": intercept, "lo": slope - half, "hi": slope + half,
            "sig": slope - half > 0 or slope + half < 0,
            # for the 95 % confidence band of the trend line (uncertainty, Folie 31/32)
            "n": len(x), "x_mean": x.mean(), "sxx": ((x - x.mean()) ** 2).sum(), "s": s_res}


def trend_band(tr: dict, x: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """95 % confidence band of the fitted trend line (not of single years)."""
    x = x.to_numpy(float)
    fit = tr["intercept"] + tr["slope"] * x
    half = T_CRIT_95[tr["n"] - 2] * tr["s"] * np.sqrt(1 / tr["n"] + (x - tr["x_mean"]) ** 2 / tr["sxx"])
    return fit - half, fit + half


def trend_metric(box, label: str, value: str, tr: dict | None, unit: str, help_text: str,
                 slope_in_delta: bool = True) -> None:
    """KPI showing a trend: green/red only if significant, grey otherwise (no false signals).

    Delta text is kept short so it is not cut off in the KPI card; details go into the help tooltip.
    """
    if tr is None:
        box.metric(label, value, help=help_text + " Für einen Trend sind mindestens 3 Jahre nötig.")
        return
    word = "signifikant" if tr["sig"] else "nicht sign."
    delta = f"{tr['slope']:+.1f} {unit}/Jahr, {word}" if slope_in_delta else word
    box.metric(label, value, delta=delta,
               delta_color="inverse" if tr["sig"] else "off", delta_arrow="auto" if tr["sig"] else "off",
               help=f"{help_text} Trend: {tr['slope']:+.1f} {unit} pro Jahr, 95 %-Intervall "
                    f"{tr['lo']:+.1f} bis {tr['hi']:+.1f} ({'signifikant' if tr['sig'] else 'nicht signifikant'}).")


def style(fig: go.Figure, height: int = 400, subtitle: str | None = None) -> go.Figure:
    """Same look for every chart (Folie 12, H7): font size, light grid, left-aligned title with subtitle,
    legend right next to the plot area (F6), fixed height so charts in one row line up (Folie 11)."""
    fig.update_layout(
        template="plotly_white", height=height, font={"size": 13, "color": "#1A2433"},
        title={"x": 0, "xanchor": "left", "font": {"size": 16},
               "subtitle": {"text": subtitle or "", "font": {"size": 13, "color": "#5A6B80"}}},
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
        legend={"yanchor": "top", "y": 1, "font": {"size": 12}},
    )
    fig.update_xaxes(gridcolor="#E5E9F0", zeroline=False)
    fig.update_yaxes(gridcolor="#E5E9F0", zeroline=False)
    return fig


daily, months, quality = load_data(DATA_PATH)

# --- Sidebar: three precise filters, bundled in one place (F4, H5) ---------------------
with st.sidebar:
    st.header("Filter")
    sel_seasons = st.multiselect("Jahreszeit", list(SEASON_COLORS), default=list(SEASON_COLORS))
    if not sel_seasons:
        st.warning("Bitte mindestens eine Jahreszeit auswählen.")
        st.stop()
    all_seasons = len(sel_seasons) == 4
    # Whole year -> calendar year (as in the standard); single seasons -> season year (winter = Dec–Feb)
    YEAR = "Jahr" if all_seasons else "Saisonjahr"

    # Coverage per year of the selection; years with months outside the data period are dropped
    m_sel = months[months["Jahreszeit"].isin(sel_seasons)]
    cov = m_sel.groupby(YEAR).agg(Monate=("Monat", "size"), ok=("ok", "sum"), Tage=("gültige_Tage", "sum"))
    expected = 3 * len(sel_seasons)
    cov = cov[cov["Monate"] == expected]
    complete = (cov["ok"] == expected) & ((cov["Tage"] >= MIN_DAYS_YEAR) | (not all_seasons))
    cov["Datenlage"] = np.where(complete, "vollständig", "unvollständig")

    years_all = cov.index.tolist()
    y_from, y_to = st.select_slider("Zeitraum (Jahre)", options=years_all, value=(years_all[0], years_all[-1]))
    limit_name = st.radio("Grenzwert für Tagesmittel", list(DAILY_LIMITS),
                          help="China: gesetzlicher Grenzwert (GB 3095-2012). "
                               "WHO: Empfehlung zum Schutz der Gesundheit (2021).")
    LIMIT = DAILY_LIMITS[limit_name]
    ONLY_COMPLETE = st.checkbox("Trends nur aus vollständigen Jahren",
                                help="Jahre mit zu wenigen gültigen Messtagen (leere Symbole) gehen dann "
                                     "nicht in die Trendberechnung ein. Mindestens 3 Jahre nötig.")

in_range = daily[YEAR].between(y_from, y_to) & daily[YEAR].isin(years_all)
sel = daily[in_range & daily["Jahreszeit"].isin(sel_seasons)]
days = sel[sel["gültig"]]  # only days with enough measured hours are evaluated

with st.sidebar:
    n_days = f"{len(days):,}".replace(",", ".")  # German thousands separator
    st.caption(f"{n_days} Tage ausgewertet, {int((~sel['gültig']).sum())} ausgelassen "
               f"(unter {MIN_HOURS} Messstunden)")

# --- Summary per year: basis for KPIs, charts and the details table ----------------------
MEAN_LABEL = "Jahresmittel" if all_seasons else "Mittel der Auswahl"
YEAR_LABEL = "Jahr" if all_seasons else "Saisonjahr"
yearly = days.groupby(YEAR).agg(
    Tage=(PM, "size"),
    Mittel=(PM, "mean"),
    Median=(PM, "median"),
    über_Grenzwert=(PM, lambda s: (s > LIMIT).mean() * 100),
    Smogtage=(PM, lambda s: (s > SMOG_LEVEL).mean() * 100),
).join(cov["Datenlage"]).reset_index().rename(columns={YEAR: "Jahr"})
y_first, y_last = int(yearly["Jahr"].iloc[0]), int(yearly["Jahr"].iloc[-1])
last = yearly.iloc[-1]
tr_mean = trend(yearly, "Jahr", "Mittel")
tr_share = trend(yearly, "Jahr", "über_Grenzwert")

# Seasons per season year (independent of the year type above, so winters are never split)
s_cov = months.groupby(["Saisonjahr", "Jahreszeit"]).agg(Monate=("Monat", "size"), ok=("ok", "sum"))
s_cov = s_cov[s_cov["Monate"] == 3]  # drop winters cut off by the data period (2010, 2015)
by_season = (daily[daily["gültig"]].groupby(["Saisonjahr", "Jahreszeit"])
             .agg(Mittel=(PM, "mean"), Smog=(PM, lambda s: (s > SMOG_LEVEL).mean() * 100))
             .join(s_cov, how="inner").reset_index())
by_season["Datenlage"] = np.where(by_season["ok"] == 3, "vollständig", "unvollständig")
by_season = by_season[by_season["Saisonjahr"].between(y_from, y_to)]
# Bonferroni-corrected, because the four season trends are compared side by side
season_trends = {s: trend(g, "Saisonjahr", "Mittel", T_CRIT_BONF4) for s, g in by_season.groupby("Jahreszeit")}
winter = by_season[by_season["Jahreszeit"] == "Winter"]

# --- Header with time range, data basis and limits of interpretation (H4) ---------------
st.title("Feinstaub in Peking: Wird die Luft über die Jahre besser?")
season_txt = "ganzes Jahr" if all_seasons else ", ".join(sel_seasons)
st.caption(
    f"{YEAR_LABEL} {y_from}–{y_to} · {season_txt} · Grenzwert {LIMIT} µg/m³ · Messstation US-Botschaft, "
    f"Stand Ende 2014  \nEine Station, nicht wetterbereinigt: Trends lassen sich nicht auf Maßnahmen zurückführen."
)

# --- KPI row (H3): benchmark = limit or trend; colors only for significant changes -------
# Short labels and deltas so nothing is cut off in the cards; details in the (?) tooltip
k1, k2, k3, k4 = st.columns(4, border=True)
if all_seasons:
    k1.metric(f"Jahresmittel {y_last}", f"{last['Mittel']:.0f} µg/m³",
              delta=f"{last['Mittel'] - CHINA_ANNUAL:+.0f} ggü. Grenzwert {CHINA_ANNUAL}",
              delta_color="inverse",
              help=f"Abstand zum China-Jahresgrenzwert ({CHINA_ANNUAL} µg/m³). "
                   f"WHO-Richtwert: {WHO_ANNUAL} µg/m³.")
else:
    k1.metric(f"{MEAN_LABEL} {y_last}", f"{last['Mittel']:.0f} µg/m³",
              delta=f"{last['Mittel'] - yearly['Mittel'].mean():+.0f} ggü. Ø {y_first}–{y_last}",
              delta_color="off", help="Mittel nur der gewählten Jahreszeiten – kein Jahresmittel, daher "
                                      "kein Vergleich mit dem Jahresgrenzwert.")
trend_metric(k2, "Trend pro Jahr", f"{tr_mean['slope']:+.1f} µg/m³" if tr_mean else "–",
             tr_mean, "µg/m³", "Lineare Regression über die Jahre.", slope_in_delta=False)
trend_metric(k3, f"Tage > {LIMIT} µg/m³ (Ø)", f"{yearly['über_Grenzwert'].mean():.0f} %",
             tr_share, "PP", f"Durchschnittlicher Anteil der Tage mit Tagesmittel über {LIMIT} µg/m³, "
                             f"{y_first}–{y_last}. PP = Prozentpunkte.")
if winter.empty:
    k4.metric("Smogtage im Winter", "–", help="Kein vollständiger Winter im Zeitraum.")
else:
    w_last = winter.iloc[-1]
    trend_metric(k4, f"Smogtage Winter {int(w_last['Saisonjahr'])}",
                 f"{w_last['Smog']:.0f} %", trend(winter, "Saisonjahr", "Smog"),
                 "PP", f"Anteil der Wintertage über {SMOG_LEVEL} µg/m³ („stark verschmutzt“). "
                       "Winter = Dezember bis Februar (unabhängig vom Jahreszeit-Filter). PP = Prozentpunkte.")

# Both charts in row 1 share the same y range so they can be compared directly (Folie 11)
row1_max = max(by_season.loc[by_season["Jahreszeit"].isin(sel_seasons), "Mittel"].max(),
               yearly["Mittel"].max()) * 1.15
if tr_mean:
    row1_max = max(row1_max, trend_band(tr_mean, yearly["Jahr"])[1].max() * 1.05)
ROW1_RANGE = [0, row1_max]

# --- Row 1: key chart top left (F2): seasons develop in opposite directions -------------
left, right = st.columns([3, 2], gap="large")

with left:
    # Title as answer (H2), worded only as strongly as the statistics allow
    scope = "Insgesamt" if all_seasons else "In der Auswahl"
    parts = [f"{scope} sinkt die Belastung" if tr_mean and tr_mean["sig"] and tr_mean["slope"] < 0
             else f"{scope} keine signifikante Verbesserung"]
    valid_tr = {s: t for s, t in season_trends.items() if t and s in sel_seasons}
    better = [s for s, t in valid_tr.items() if t["sig"] and t["slope"] < 0]
    if better:
        parts.append(f"{' und '.join(better)} {'wird' if len(better) == 1 else 'werden'} signifikant sauberer")
    if valid_tr:
        worst = max(valid_tr, key=lambda s: valid_tr[s]["slope"])
        if valid_tr[worst]["slope"] > 0:
            parts.append(f"{worst} {'signifikant' if valid_tr[worst]['sig'] else 'tendenziell'} schlechter")

    fig = go.Figure()
    for season in [s for s in SEASON_COLORS if s in sel_seasons]:
        g = by_season[by_season["Jahreszeit"] == season]
        t = season_trends.get(season)
        name = f"{season} ({t['slope']:+.0f} µg/m³/Jahr{', sign.' if t['sig'] else ''})" if t else season
        # Filled symbol = complete data, open symbol = months with too few valid days
        symbols = [SEASON_SYMBOLS[season] + ("" if d == "vollständig" else "-open") for d in g["Datenlage"]]
        fig.add_trace(go.Scatter(x=g["Saisonjahr"], y=g["Mittel"], name=name, mode="lines+markers",
                                 line={"color": SEASON_COLORS[season], "width": 3},
                                 marker={"symbol": symbols, "size": 11, "line": {"width": 2}}))
    # Main statement as title, details as subtitle, so the title is not cut off
    fig.update_layout(title=parts[0], legend_title_text="Jahreszeit (Trend pro Jahr)",
                      xaxis_title="Saisonjahr (Winter = Dez. des Vorjahres bis Feb.)",
                      yaxis_title=f"Mittel {PM_LABEL}")
    style(fig, height=440, subtitle=", ".join(parts[1:]) if len(parts) > 1 else "Mittel der Tagesmittel je Jahreszeit")
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=ROW1_RANGE)
    st.plotly_chart(fig, width="stretch")
    st.caption("Leere Symbole: zu wenige Messtage. „sign.“: signifikant nach Bonferroni-Korrektur. "
               "Nur 4–5 Jahre, Trends daher unsicher; der Winteranstieg stammt v. a. aus dem Smog-Winter 2013.")

with right:
    # Annual mean over time with linear trend (A: Zeitverlauf -> Linie)
    trend_txt = ("zu wenige Jahre für einen Trend" if tr_mean is None else
                 f"{'signifikanter' if tr_mean['sig'] else 'kein signifikanter'} Trend "
                 f"({tr_mean['slope']:+.1f} µg/m³ pro Jahr)")
    fig = go.Figure()
    if tr_mean:
        # Uncertainty of the trend as a light band (Folie 31/32), drawn first so it lies behind the data
        lo, hi = trend_band(tr_mean, yearly["Jahr"])
        fig.add_trace(go.Scatter(x=list(yearly["Jahr"]) + list(yearly["Jahr"][::-1]), y=list(hi) + list(lo[::-1]),
                                 mode="lines", fill="toself", fillcolor="rgba(90,107,128,0.15)", line={"width": 0},
                                 hoverinfo="skip", name="95 %-Band des Trends"))
        fig.add_trace(go.Scatter(x=yearly["Jahr"], y=tr_mean["intercept"] + tr_mean["slope"] * yearly["Jahr"],
                                 mode="lines", name="linearer Trend",
                                 line={"color": "#5A6B80", "dash": "dot", "width": 2}))
    symbols = ["circle" if d == "vollständig" else "circle-open" for d in yearly["Datenlage"]]
    fig.add_trace(go.Scatter(x=yearly["Jahr"], y=yearly["Mittel"], mode="lines+markers+text", name=MEAN_LABEL,
                             text=yearly["Mittel"].round(0), texttemplate="%{text:.0f}",
                             textposition="top center", line={"color": ACCENT, "width": 3},
                             marker={"symbol": symbols, "size": 11, "line": {"width": 2}}))
    if all_seasons:  # annual limits only apply to a full year
        for value, label in [(CHINA_ANNUAL, "China-Grenzwert"), (WHO_ANNUAL, "WHO-Richtwert")]:
            fig.add_hline(y=value, line_dash="dash", line_color=LIMIT_COLOR,
                          annotation_text=f"{label} {value} µg/m³", annotation_position="top left",
                          annotation_font_color=LIMIT_COLOR)
    fig.update_layout(title=MEAN_LABEL, showlegend=False,
                      xaxis_title=YEAR_LABEL, yaxis_title=f"{MEAN_LABEL} {PM_LABEL}")
    style(fig, height=440, subtitle=trend_txt[0].upper() + trend_txt[1:])
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=ROW1_RANGE)  # 0 included so the distance to the limits is honest
    st.plotly_chart(fig, width="stretch")
    st.caption("Gepunktet: Trend, Band: 95 %-Konfidenzband des Trends. Leere Kreise: unvollständige Jahre.")

# --- Row 2: when to act? month x year heatmap (sequential scale for values, C1) ---------
# Rows follow the same year type as the filter, so no stray December row from the previous year appears
heat = days.pivot_table(index=YEAR, columns="Monat", values=PM, aggfunc="mean")
if YEAR == "Saisonjahr":  # season year starts with December of the previous year
    heat = heat[[m for m in [12, *range(1, 12)] if m in heat.columns]]
ok = months.set_index([YEAR, "Monat"])["ok"].unstack().reindex(index=heat.index, columns=heat.columns)
labels = heat.round(0).astype("Int64").astype(str).where(heat.notna(), "") + np.where(ok == False, "*", "")  # noqa: E712
month_means = heat.mean()
peak_month = MONTH_NAMES[int(month_means.idxmax()) - 1]
peak = heat.stack().idxmax()
peak_cal_year = peak[0] - 1 if YEAR == "Saisonjahr" and peak[1] == 12 else peak[0]  # calendar year for the text
fig = px.imshow(heat, x=[MONTHS[m - 1] for m in heat.columns], y=heat.index.astype(str),
                color_continuous_scale="YlOrRd", zmin=0, aspect="auto",
                labels={"x": "Monat", "y": YEAR_LABEL, "color": PM_LABEL},
                title=f"Im Mittel am stärksten belastet: {peak_month}")
fig.update_traces(text=labels.to_numpy(), texttemplate="%{text}", hovertemplate="%{x} %{y}: %{z:.0f} µg/m³")
style(fig, height=340,
      subtitle=f"Spitzenmonat: {MONTH_NAMES[peak[1] - 1]} {peak_cal_year} ({heat.loc[peak]:.0f} µg/m³)")
fig.update_layout(coloraxis_colorbar_title_text=PM_LABEL)
fig.update_xaxes(showgrid=False)
fig.update_yaxes(showgrid=False)
st.plotly_chart(fig, width="stretch")
st.caption("Monatsmittel. *: zu wenige gültige Messtage."
           + ("" if YEAR == "Jahr" else " „Dez“ = Dezember des Vorjahres."))

# --- Info box: excluded data and problems in the dataset (transparency, H4) ---------------
bad = months[~months["ok"]]
bad_years = ", ".join(str(y) for y in sorted(bad["Jahr"].unique()))
Q = quality


def de(n: int) -> str:
    """German thousands separator."""
    return f"{n:,}".replace(",", ".")


gap_diff = Q["around"] - Q["overall"]
# rough threshold: below ~10 µg/m³ no meaningful difference at these levels
gap_txt = ("kein Hinweis auf systematische Lücken" if abs(gap_diff) < 10
           else "Lücken möglicherweise nicht zufällig")
missing_years_txt = ", ".join(f"{y}: {de(n)}" for y, n in Q["missing_by_year"].items())

# Data basis in a collapsed box: always available, but does not push the charts down (F5)
with st.expander("Datengrundlage und Einschränkungen"):
    st.markdown(f"""
- **Fehlende Messwerte:** {de(Q['missing'])} von {de(Q['hours'])} Stunden ({Q['missing_pct']:.1f} %), nicht ersetzt.
  Je Jahr: {missing_years_txt}.
- **Ausgelassene Tage:** {Q['days_none'] + Q['days_partial']} von {de(Q['days'])} (unter {MIN_HOURS} Messstunden),
  in der Auswahl {int((~sel['gültig']).sum())}.
- **Unvollständige Jahre:** {len(bad)} Monate in {bad_years} unter der Mindestzahl gültiger Tage (GB 3095-2012).
  Winter 2010 und 2015 liegen nur teilweise im Messzeitraum.
- **Lücken:** {gap_txt} (Median daneben {Q['around']:.0f}, insgesamt {Q['overall']:.0f} µg/m³);
  längste Lücke {Q['gap_hours']} Stunden ab {Q['gap_start']:%d.%m.%Y}.
- **Auffällige Werte:** {Q['zeros']} Stunden mit 0 µg/m³, Höchstwert {Q['max']:.0f} µg/m³
  am {Q['max_time']:%d.%m.%Y} – beibehalten.
- **Nicht ausgewertet:** Tagesverlauf und Wetterspalten (Thema des ersten Dashboards).
- **Quelle:** UCI „Beijing PM2.5“ (Liang et al. 2015), Messstation US-Botschaft. Die CSV wurde nicht verändert.
""")

# --- Row 3: tabs with background analyses and details (F5) ------------------------------
tab_limit, tab_levels, tab_dist, tab_quality, tab_data = st.tabs(
    ["Tage über Grenzwert", "Luftqualitätsstufen", "Verteilung", "Datenqualität", "Details"])

with tab_limit:
    # Share of days above the limit: bars from 0, natural year order (B1, B5); incomplete years hatched (C6)
    if tr_share and tr_share["sig"]:
        title = f"Anteil der Tage über {LIMIT} µg/m³ ändert sich signifikant"
        subtitle = f"{tr_share['slope']:+.1f} Prozentpunkte pro Jahr"
    else:
        title = f"Kein signifikanter Trend beim Anteil der Tage über {LIMIT} µg/m³"
        subtitle = (f"Je Jahr {yearly['über_Grenzwert'].min():.0f}–{yearly['über_Grenzwert'].max():.0f} % "
                    "der Tage über dem Grenzwert")
    fig = px.bar(yearly, x="Jahr", y="über_Grenzwert", color="Datenlage",
                 pattern_shape="Datenlage", color_discrete_map=DATA_STATUS_COLORS,
                 pattern_shape_map={"vollständig": "", "unvollständig": "/"},
                 category_orders={"Datenlage": list(DATA_STATUS_COLORS)},
                 labels={"über_Grenzwert": "Anteil Tage über Grenzwert (%)", "Jahr": YEAR_LABEL}, title=title)
    # Labels above the bars, so they stay readable on hatched bars too
    fig.update_traces(texttemplate="%{y:.0f} %", textposition="outside", cliponaxis=False)
    style(fig, height=420, subtitle=subtitle)
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, width="stretch")
    st.caption(("WHO-Richtwert an fast allen Tagen überschritten. " if LIMIT == 15 else "")
               + "Anteile, da Jahre unterschiedlich viele gültige Tage haben. Beschreibend, keine formale "
                 "Grenzwertprüfung (China: 95., WHO: 99. Perzentil).")

with tab_levels:
    # Shares over time -> stacked bars (A, W 10); ordinal levels keep their natural order (B5)
    shares = (days.groupby([YEAR, "Stufe"], observed=False).size()
              .groupby(level=0).transform(lambda s: s / s.sum() * 100).rename("Anteil").reset_index())
    good = shares[shares["Stufe"].isin(LEVEL_NAMES[:2])].groupby(YEAR)["Anteil"].sum()
    fig = px.bar(shares, x=YEAR, y="Anteil", color="Stufe", color_discrete_map=LEVEL_COLORS,
                 category_orders={"Stufe": LEVEL_NAMES},
                 labels={"Anteil": "Anteil der Tage (%)", YEAR: YEAR_LABEL, "Stufe": "Luftqualität (µg/m³)"},
                 title=f"Nur an {good.min():.0f}–{good.max():.0f} % der Tage ist die Luft gut oder mäßig")
    style(fig, height=420, subtitle="Anteil der Tage je Luftqualitätsstufe")
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(legend={"traceorder": "reversed"})  # legend order = stacking order (D2)
    st.plotly_chart(fig, width="stretch")
    st.caption("Stufen nach HJ 633-2012. Blau: unter, Orange/Rot: über dem China-Grenzwert.")

with tab_dist:
    # Many distributions side by side -> boxplot per year (Folie 20), optionally violin with box (Folie 21).
    # Log scale: daily means span about two orders of magnitude (Folie 5, B4).
    # TEST: violin variant can be switched on to compare both forms; remove the switch after deciding.
    dist_form = st.radio("Darstellung", ["Boxplot", "Violine mit Box (Test)"], horizontal=True,
                         label_visibility="collapsed")
    # Everything is drawn on log10 values with a linear axis whose ticks are labelled in µg/m³.
    # This way Plotly computes quartiles, whiskers and the density on the log scale, matching the axis.
    # (On a real log axis, Plotly would compute whisker fences and violin density on the linear scale:
    # the lower fence would be negative and a single clean day, e.g. 3 µg/m³ in 2012, would stretch the
    # whisker far down; violins would look distorted.)
    TICKS = [2, 5, 10, 20, 50, 100, 200, 500]
    fig = go.Figure()
    for yr, g in days.groupby(YEAR):
        logv = np.log10(g[PM].to_numpy())
        common = {"x": [yr] * len(logv), "y": logv, "name": str(yr), "line": {"color": ACCENT, "width": 2},
                  "fillcolor": "rgba(31,78,121,0.12)", "customdata": g[PM].to_numpy(),
                  "hovertemplate": f"{yr}: %{{customdata:.0f}} µg/m³<extra></extra>"}
        if dist_form == "Boxplot":
            fig.add_trace(go.Box(**common, width=0.6, boxpoints="outliers",
                                 marker={"color": ACCENT, "size": 7, "symbol": "circle-open",
                                         "line": {"width": 1.5}}))
        else:
            # Density only within the observed range (spanmode "hard"), so no impossible values appear (D7)
            fig.add_trace(go.Violin(**common, width=0.8, spanmode="hard", points="outliers",
                                    box={"visible": True, "width": 0.25, "fillcolor": "white",
                                         "line": {"color": ACCENT, "width": 1.5}},
                                    meanline={"visible": False},
                                    marker={"color": ACCENT, "size": 7, "symbol": "circle-open",
                                            "line": {"width": 1.5}}))
    fig.update_xaxes(dtick=1, showgrid=False)
    lo_v, hi_v = days[PM].min(), days[PM].max()
    fig.update_yaxes(range=[np.log10(max(lo_v, 1) * 0.8), np.log10(hi_v * 1.25)],
                     tickvals=np.log10(TICKS), ticktext=[str(t) for t in TICKS])
    for value, label in [(LIMIT, limit_name.split(" (")[0]), (SMOG_LEVEL, "stark verschmutzt")]:
        fig.add_hline(y=np.log10(value), line={"color": LIMIT_COLOR, "dash": "dash", "width": 1.5},
                      annotation_text=f"{label} {value} µg/m³", annotation_position="top right",
                      annotation_font={"color": LIMIT_COLOR, "size": 12},
                      annotation_bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(title="Die Spannweite bleibt groß: saubere und extreme Tage in jedem Jahr",
                      showlegend=False, xaxis_title=YEAR_LABEL, yaxis_title=f"Tagesmittel {PM_LABEL}")
    style(fig, height=480, subtitle="Verteilung der Tagesmittel je Jahr (logarithmische Achse)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Box: mittlere 50 % der Tage, Strich: Median, Antennen: 1,5 × Quartilsabstand (auf der "
               "Log-Skala), Kreise: Ausreißer."
               + (" Breite der Violine: wie viele Tage auf diesem Niveau liegen." if dist_form != "Boxplot" else ""))

with tab_quality:
    # Valid days per month: sequential scale, months below the minimum marked (C6: symbol + color)
    q = months.pivot_table(index="Jahr", columns="Monat", values="gültige_Tage")
    q_ok = months.pivot_table(index="Jahr", columns="Monat", values="ok")
    q_text = q.astype(int).astype(str) + np.where(q_ok == 0, "*", "")
    fig = px.imshow(q, x=MONTHS, y=q.index.astype(str), color_continuous_scale="Blues", zmin=0, zmax=31,
                    aspect="auto", labels={"x": "Monat", "y": "Jahr", "color": "gültige Tage"},
                    title=f"{len(bad)} Monate unter der Mindestzahl gültiger Messtage (in {bad_years})")
    fig.update_traces(text=q_text.to_numpy(), texttemplate="%{text}")
    style(fig, height=340, subtitle="Gültige Messtage je Monat")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Nach GB 3095-2012: gültiger Tag ab {MIN_HOURS} Messstunden; *: unter {MIN_DAYS_MONTH} "
               f"(Februar {MIN_DAYS_FEB}) gültigen Tagen; ein Jahr braucht {MIN_DAYS_YEAR} gültige Tage.")

with tab_data:
    table = yearly.rename(columns={"Jahr": YEAR_LABEL, "Tage": "gültige Tage",
                                   "Mittel": f"{MEAN_LABEL} (µg/m³)", "Median": "Median (µg/m³)",
                                   "über_Grenzwert": f"Tage über {LIMIT} µg/m³ (%)",
                                   "Smogtage": f"Tage über {SMOG_LEVEL} µg/m³ (%)"})
    num_cols = [c for c in table.columns if "(" in c]
    # Numbers right-aligned with the same number of decimals (D9)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={YEAR_LABEL: st.column_config.NumberColumn(format="%d")}
                 | {c: st.column_config.NumberColumn(format="%.1f") for c in num_cols})
    st.caption("„unvollständig“: mindestens ein Monat oder das Jahr unter der Mindestzahl gültiger Tage.")
