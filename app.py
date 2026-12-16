from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.calculations import compute_thi, stull_wet_bulb, validate_simulator_inputs
from src.data_loader import (
    get_annual_climate_by_municipality,
    get_era5_clusters,
    get_period_analysis,
    load_hourly_climate,
    load_ibge_poultry,
)

st.set_page_config(
    page_title="Análise Climática e Avicultura — Lago de Itaipu",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRIMARY_GREEN = "#164E3D"
GREEN_ACCENT = "#1E6B52"
TEMP_ORANGE = "#EA580C"
HUMIDITY_BLUE = "#0284C7"
ALERT_RED = "#DC2626"

MONTH_NAMES = {
    1: "Janeiro",
    2: "Fevereiro",
    3: "Março",
    4: "Abril",
    5: "Maio",
    6: "Junho",
    7: "Julho",
    8: "Agosto",
    9: "Setembro",
    10: "Outubro",
    11: "Novembro",
    12: "Dezembro",
}

MONTH_SHORT = {
    1: "Jan",
    2: "Fev",
    3: "Mar",
    4: "Abr",
    5: "Mai",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Set",
    10: "Out",
    11: "Nov",
    12: "Dez",
}


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def format_months_summary(
    selected_months: tuple[int, ...],
    all_months: list[int],
) -> tuple[str, str, str]:
    """Retorna (rotulo_longo, rotulo_curto, sufixo_arquivo) para os meses escolhidos."""
    if list(selected_months) == all_months:
        return "Todos os meses (Jan–Dez)", "Jan–Dez", "todos_meses"
    if len(selected_months) == 1:
        m = selected_months[0]
        return MONTH_NAMES.get(m, str(m)), MONTH_SHORT.get(m, str(m)), f"mes_{m:02d}"
    long_lbl = ", ".join(MONTH_NAMES.get(m, str(m)) for m in selected_months)
    short_lbl = ", ".join(MONTH_SHORT.get(m, str(m)) for m in selected_months)
    slug = "meses_" + "_".join(f"{m:02d}" for m in selected_months)
    return long_lbl, short_lbl, slug


def select_all_months(all_months: list[int]) -> None:
    st.session_state["sel_meses"] = list(all_months)


def inject_custom_css() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, .stApp, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .stApp {
            background-color: #F4F6F8;
        }

        /* Oculta completamente a barra lateral e seu botão de controle */
        section[data-testid="stSidebar"],
        button[data-testid="stSidebarCollapsedControl"],
        div[data-testid="collapsedControl"] {
            display: none !important;
        }

        .main .block-container {
            max-width: 1380px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }

        /* Cabeçalho estilo Appsmith */
        .app-header {
            border-left: 5px solid #164E3D;
            padding-left: 16px;
            margin-bottom: 1.25rem;
        }
        .app-header h1 {
            color: #164E3D;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 4px 0;
            line-height: 1.2;
            letter-spacing: -0.02em;
        }
        .app-header p {
            color: #64748B;
            font-size: 0.95rem;
            margin: 0;
        }

        /* Cartões brancos com borda fina e cantos arredondados */
        div[class*="st-key-card_"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 1rem 1.2rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }

        /* Linha de KPIs */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
            gap: 12px;
            margin: 0.75rem 0 1.25rem 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.60rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 4px;
        }
        .kpi-temp { color: #EA580C; }
        .kpi-hum  { color: #0284C7; }
        .kpi-thi  { color: #164E3D; }
        .kpi-crit { color: #DC2626; }

        /* Títulos e divisores de seção */
        .section-divider {
            border: none;
            border-top: 1px solid #CBD5E1;
            margin: 2rem 0 1.25rem 0;
        }
        .section-title {
            color: #164E3D;
            font-size: 1.30rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }
        .section-subtitle {
            color: #64748B;
            font-size: 0.88rem;
            margin: 0 0 1rem 0;
        }
        .card-title {
            color: #1E293B;
            font-size: 0.96rem;
            font-weight: 600;
            margin: 0 0 0.5rem 0;
        }

        /* Botões de download verdes */
        div[data-testid="stDownloadButton"] > button {
            background-color: #164E3D !important;
            color: #FFFFFF !important;
            border: 1px solid #164E3D !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            padding: 0.45rem 1rem !important;
            transition: background-color 0.15s ease;
        }
        div[data-testid="stDownloadButton"] > button:hover {
            background-color: #103B2E !important;
            border-color: #103B2E !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stDownloadButton"] > button:focus {
            box-shadow: 0 0 0 2px rgba(22, 78, 61, 0.25) !important;
        }

        /* Rodapé centralizado */
        .app-footer {
            text-align: center;
            color: #64748B;
            font-size: 0.82rem;
            padding: 1.5rem 0 0.5rem 0;
            border-top: 1px solid #CBD5E1;
            margin-top: 2.25rem;
        }
        </style>
        """
    )


def style_plotly(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#1F2937", size=12),
        height=height,
        margin=dict(l=16, r=16, t=42, b=24),
        title_font=dict(size=14, color="#1E293B"),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig


def render_section_header(title: str, subtitle: str, with_divider: bool = True) -> None:
    divider_html = '<hr class="section-divider">' if with_divider else ""
    st.html(
        f"""
        {divider_html}
        <div class="section-title">{title}</div>
        <div class="section-subtitle">{subtitle}</div>
        """
    )


@st.cache_data
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Codifica em UTF-8 com BOM para abrir acentos corretamente no Excel (Windows)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def build_aggregated_series(df_mun: pd.DataFrame, granularity: str) -> pd.DataFrame:
    if df_mun.empty:
        return pd.DataFrame()

    if granularity == "Mensal":
        agg = (
            df_mun.assign(periodo=df_mun["data_hora"].dt.to_period("M").dt.to_timestamp())
            .groupby("periodo", as_index=False)
            .agg(
                temp_media_c=("temperatura_c", "mean"),
                temp_max_c=("temperatura_c", "max"),
                temp_min_c=("temperatura_c", "min"),
                umidade_media_pct=("umidade_pct", "mean"),
                thi_medio=("thi_continuo", "mean"),
                thi_max=("thi_continuo", "max"),
                bulbo_umido_medio_c=("bulbo_umido_estimado_c", "mean"),
            )
        )
        return agg.sort_values("periodo")

    if granularity == "Diária":
        agg = (
            df_mun.assign(periodo=df_mun["data_hora"].dt.floor("D"))
            .groupby("periodo", as_index=False)
            .agg(
                temp_media_c=("temperatura_c", "mean"),
                temp_max_c=("temperatura_c", "max"),
                temp_min_c=("temperatura_c", "min"),
                umidade_media_pct=("umidade_pct", "mean"),
                thi_medio=("thi_continuo", "mean"),
                thi_max=("thi_continuo", "max"),
                bulbo_umido_medio_c=("bulbo_umido_estimado_c", "mean"),
            )
        )
        return agg.sort_values("periodo")

    cols = [
        "data_hora",
        "temperatura_c",
        "umidade_pct",
        "pressao_hpa",
        "bulbo_umido_estimado_c",
        "thi_continuo",
    ]
    available = [c for c in cols if c in df_mun.columns]
    return df_mun[available].rename(columns={"data_hora": "periodo"}).sort_values("periodo")


def main() -> None:
    inject_custom_css()

    # ================= CABEÇALHO =================
    st.html(
        """
        <div class="app-header">
            <h1>Análise Climática e Avicultura</h1>
            <p>16 municípios lindeiros ao Lago de Itaipu (PR e MS) &bull; Séries horárias ERA5/Open-Meteo (2019–2025) e efetivo de galináceos PPM/IBGE</p>
        </div>
        """
    )

    try:
        df_hourly = load_hourly_climate()
        df_ibge = load_ibge_poultry()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    mun_uf_df = (
        df_hourly[["municipio", "uf"]]
        .drop_duplicates()
        .assign(
            municipio=lambda d: d["municipio"].astype(str),
            uf=lambda d: d["uf"].astype(str),
        )
        .sort_values(["municipio", "uf"])
        .reset_index(drop=True)
    )
    mun_options = mun_uf_df["municipio"].tolist()
    mun_to_uf = dict(zip(mun_uf_df["municipio"], mun_uf_df["uf"]))
    years_available = sorted(df_hourly["ano"].unique().astype(int).tolist())
    months_available = sorted(df_hourly["mes"].unique().astype(int).tolist())

    if "sel_meses" not in st.session_state:
        st.session_state["sel_meses"] = list(months_available)

    # ================= CARTÃO DE FILTROS (RF01, RF02, RF05) =================
    with st.container(border=True, key="card_filtros"):
        f1, f2, f3, f4 = st.columns([2.2, 1, 1, 1.2])
        with f1:
            selected_mun = st.selectbox(
                "Município",
                options=mun_options,
                format_func=lambda m: f"{m} ({mun_to_uf.get(m, '')})",
                key="sel_mun",
            )
            selected_uf = mun_to_uf.get(selected_mun, "")
        with f2:
            ano_ini = st.selectbox(
                "Ano inicial",
                options=years_available,
                index=0,
                key="sel_ano_ini",
            )
        with f3:
            valid_end_years = [y for y in years_available if y >= ano_ini]
            if "sel_ano_fim" in st.session_state and st.session_state["sel_ano_fim"] not in valid_end_years:
                st.session_state["sel_ano_fim"] = valid_end_years[-1]
            ano_fim = st.selectbox(
                "Ano final",
                options=valid_end_years,
                index=len(valid_end_years) - 1,
                key="sel_ano_fim",
            )
        with f4:
            threshold_c = st.number_input(
                "Limiar de temperatura (°C)",
                min_value=20.0,
                max_value=45.0,
                value=32.0,
                step=0.5,
                format="%.1f",
                key="inp_limiar",
            )

        m1, m2 = st.columns([5.0, 1.1], vertical_alignment="bottom")
        with m1:
            selected_months_raw = st.multiselect(
                "Meses",
                options=months_available,
                format_func=lambda m: MONTH_NAMES.get(m, str(m)),
                placeholder="Selecione um ou mais meses...",
                key="sel_meses",
            )
        with m2:
            st.button(
                "Todos os meses",
                on_click=select_all_months,
                args=(months_available,),
                disabled=(len(selected_months_raw) == len(months_available)),
                width="stretch",
                key="btn_all_months",
            )

    if not selected_months_raw:
        st.warning(
            "Nenhum mês selecionado. Escolha **pelo menos um mês** no filtro acima para exibir os indicadores climáticos, gráficos e exportações."
        )
        st.stop()

    selected_months = tuple(sorted(int(m) for m in selected_months_raw))
    months_long_label, months_short_label, months_slug = format_months_summary(
        selected_months, months_available
    )

    # ================= CÁLCULOS EM CACHE =================
    df_episodes_all, df_summary_16 = get_period_analysis(
        df_hourly, ano_ini, ano_fim, selected_months, float(threshold_c)
    )
    df_annual_all = get_annual_climate_by_municipality(
        df_hourly, df_episodes_all, ano_ini, ano_fim, selected_months, float(threshold_c)
    )
    era5_clusters = get_era5_clusters(df_hourly)

    mask_mun = (
        (df_hourly["municipio"].astype(str) == selected_mun)
        & (df_hourly["ano"] >= ano_ini)
        & (df_hourly["ano"] <= ano_fim)
        & (df_hourly["mes"].isin(selected_months))
    )
    df_mun_hourly = df_hourly.loc[mask_mun].copy()
    df_mun_episodes = df_episodes_all.loc[
        df_episodes_all["municipio"].astype(str) == selected_mun
    ].copy()
    df_mun_annual = df_annual_all.loc[df_annual_all["municipio"] == selected_mun].copy()

    total_h = len(df_mun_hourly)
    temp_media = float(df_mun_hourly["temperatura_c"].mean()) if total_h else 0.0
    temp_max = float(df_mun_hourly["temperatura_c"].max()) if total_h else 0.0
    umid_media = float(df_mun_hourly["umidade_pct"].mean()) if total_h else 0.0
    thi_medio = float(df_mun_hourly["thi_continuo"].mean()) if total_h else 0.0
    thi_max = float(df_mun_hourly["thi_continuo"].max()) if total_h else 0.0
    crit_h = int((df_mun_hourly["temperatura_c"] >= threshold_c).sum()) if total_h else 0
    pct_crit = (crit_h / total_h * 100.0) if total_h else 0.0
    qtd_ep = len(df_mun_episodes)

    # ================= LINHA DE CARTÕES KPI =================
    st.html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Temperatura Média</div>
                <div class="kpi-value kpi-temp">{temp_media:.2f} °C</div>
                <div class="kpi-sub">{selected_mun} ({selected_uf})</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Temperatura Máxima</div>
                <div class="kpi-value kpi-temp">{temp_max:.2f} °C</div>
                <div class="kpi-sub">{ano_ini}–{ano_fim} &bull; {months_short_label}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Umidade Relativa Média</div>
                <div class="kpi-value kpi-hum">{umid_media:.1f} %</div>
                <div class="kpi-sub">{fmt_int(total_h)} horas analisadas</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">THI Médio</div>
                <div class="kpi-value kpi-thi">{thi_medio:.2f}</div>
                <div class="kpi-sub">0,85·T + 0,15·Tbu</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">THI Máximo</div>
                <div class="kpi-value kpi-thi">{thi_max:.2f}</div>
                <div class="kpi-sub">Stull (2011)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Horas ≥ {threshold_c:.1f} °C</div>
                <div class="kpi-value kpi-crit">{fmt_int(crit_h)}</div>
                <div class="kpi-sub">{pct_crit:.2f}% do período</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Episódios de Calor</div>
                <div class="kpi-value kpi-crit">{fmt_int(qtd_ep)}</div>
                <div class="kpi-sub">Horas consecutivas</div>
            </div>
        </div>
        """
    )

    # ==================================================================
    # SEÇÃO 1: ANÁLISE CLIMÁTICA HISTÓRICA (RF03, RF04)
    # ==================================================================
    render_section_header(
        "Análise climática histórica",
        f"Evolução temporal de temperatura, umidade relativa e THI para {selected_mun} ({selected_uf}) entre {ano_ini} e {ano_fim} ({months_long_label}).",
        with_divider=True,
    )

    with st.container(border=True, key="card_hist_ctrl"):
        granularity = st.radio(
            "Granularidade temporal dos gráficos e da tabela",
            options=["Mensal", "Diária", "Horária"],
            horizontal=True,
        )
        if granularity == "Horária" and total_h > 15000:
            st.caption(
                f"Exibindo {fmt_int(total_h)} registros horários. Para interação mais leve, selecione 1–2 anos, menos meses ou use Mensal/Diária."
            )

    df_series = build_aggregated_series(df_mun_hourly, granularity)
    monthly_mode = "lines+markers" if granularity == "Mensal" else "lines"

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        with st.container(border=True, key="card_hist_tu"):
            fig_tu = make_subplots(specs=[[{"secondary_y": True}]])
            if granularity in ("Mensal", "Diária"):
                fig_tu.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["temp_max_c"],
                        name="Temp. Máxima (°C)",
                        mode=monthly_mode,
                        line=dict(color=ALERT_RED, width=1.4, dash="dot"),
                    ),
                    secondary_y=False,
                )
                fig_tu.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["temp_media_c"],
                        name="Temp. Média (°C)",
                        mode=monthly_mode,
                        line=dict(color=TEMP_ORANGE, width=2.2),
                    ),
                    secondary_y=False,
                )
                fig_tu.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["umidade_media_pct"],
                        name="Umidade Média (%)",
                        mode=monthly_mode,
                        line=dict(color=HUMIDITY_BLUE, width=1.8),
                        opacity=0.85,
                    ),
                    secondary_y=True,
                )
            else:
                fig_tu.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["temperatura_c"],
                        name="Temperatura (°C)",
                        line=dict(color=TEMP_ORANGE, width=1.3),
                    ),
                    secondary_y=False,
                )
                fig_tu.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["umidade_pct"],
                        name="Umidade (%)",
                        line=dict(color=HUMIDITY_BLUE, width=1.2),
                        opacity=0.75,
                    ),
                    secondary_y=True,
                )

            fig_tu.add_hline(
                y=threshold_c,
                line_dash="dash",
                line_color=ALERT_RED,
                annotation_text=f"Limiar {threshold_c:.1f} °C",
                secondary_y=False,
            )
            fig_tu.update_layout(
                title=f"Temperatura e Umidade Relativa ({granularity})",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_tu.update_yaxes(title_text="Temperatura (°C)", secondary_y=False)
            fig_tu.update_yaxes(title_text="Umidade (%)", range=[0, 105], secondary_y=True)
            st.plotly_chart(style_plotly(fig_tu), width="stretch")

    with col_h2:
        with st.container(border=True, key="card_hist_thi"):
            fig_thi = go.Figure()
            if granularity in ("Mensal", "Diária"):
                fig_thi.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["thi_max"],
                        name="THI Máximo",
                        mode=monthly_mode,
                        line=dict(color="#15803D", width=1.5, dash="dot"),
                    )
                )
                fig_thi.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["thi_medio"],
                        name="THI Médio",
                        mode=monthly_mode,
                        line=dict(color=PRIMARY_GREEN, width=2.3),
                        fill="tozeroy",
                        fillcolor="rgba(22, 78, 61, 0.10)",
                    )
                )
            else:
                fig_thi.add_trace(
                    go.Scatter(
                        x=df_series["periodo"],
                        y=df_series["thi_continuo"],
                        name="THI Horário",
                        line=dict(color=PRIMARY_GREEN, width=1.4),
                    )
                )
            fig_thi.update_layout(
                title=f"Evolução do THI ({granularity})",
                hovermode="x unified",
                yaxis_title="THI",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(style_plotly(fig_thi), width="stretch")

    col_h3, col_h4 = st.columns(2)
    with col_h3:
        with st.container(border=True, key="card_hist_ciclo"):
            hourly_profile = (
                df_mun_hourly.groupby("hora", as_index=False)
                .agg(
                    temp_media_c=("temperatura_c", "mean"),
                    thi_medio=("thi_continuo", "mean"),
                    umidade_media_pct=("umidade_pct", "mean"),
                )
                .sort_values("hora")
            )
            fig_prof = make_subplots(specs=[[{"secondary_y": True}]])
            fig_prof.add_trace(
                go.Scatter(
                    x=hourly_profile["hora"],
                    y=hourly_profile["temp_media_c"],
                    name="Temp. Média (°C)",
                    mode="lines+markers",
                    line=dict(color=TEMP_ORANGE, width=2),
                ),
                secondary_y=False,
            )
            fig_prof.add_trace(
                go.Scatter(
                    x=hourly_profile["hora"],
                    y=hourly_profile["thi_medio"],
                    name="THI Médio",
                    mode="lines+markers",
                    line=dict(color=PRIMARY_GREEN, width=2),
                ),
                secondary_y=False,
            )
            fig_prof.add_trace(
                go.Scatter(
                    x=hourly_profile["hora"],
                    y=hourly_profile["umidade_media_pct"],
                    name="Umidade Média (%)",
                    mode="lines+markers",
                    line=dict(color=HUMIDITY_BLUE, dash="dot"),
                ),
                secondary_y=True,
            )
            fig_prof.update_layout(
                title=f"Ciclo Diário Médio (0h–23h) — {months_short_label}",
                xaxis=dict(title="Hora do dia", dtick=2),
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_prof.update_yaxes(title_text="Temperatura (°C) / THI", secondary_y=False)
            fig_prof.update_yaxes(title_text="Umidade (%)", secondary_y=True)
            st.plotly_chart(style_plotly(fig_prof), width="stretch")

    with col_h4:
        with st.container(border=True, key="card_hist_tabela"):
            st.markdown(
                f'<div class="card-title">Tabela histórica ({granularity}) — {selected_mun} ({months_short_label})</div>',
                unsafe_allow_html=True,
            )
            if granularity == "Horária" and len(df_series) > 5000:
                st.caption("Exibindo as primeiras 5.000 linhas; o botão abaixo exporta a série completa.")
                st.dataframe(df_series.head(5000), width="stretch", hide_index=True, height=285)
            else:
                st.dataframe(df_series, width="stretch", hide_index=True, height=315)
            st.download_button(
                label=f"⬇️ Baixar série {granularity.lower()} (CSV)",
                data=to_csv_bytes(df_series),
                file_name=f"serie_{granularity.lower()}_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}.csv",
                mime="text/csv",
                key="dl_hist_series",
            )

    # ==================================================================
    # SEÇÃO 2: EPISÓDIOS DE CALOR (RF05, RF06)
    # ==================================================================
    render_section_header(
        "Episódios de calor",
        f"Sequências consecutivas de horas com temperatura ≥ {threshold_c:.1f} °C em {selected_mun} ({selected_uf}) | Meses: {months_long_label}.",
        with_divider=True,
    )

    maior_dur = int(df_mun_episodes["duracao_horas"].max()) if qtd_ep > 0 else 0
    media_dur = float(df_mun_episodes["duracao_horas"].mean()) if qtd_ep > 0 else 0.0
    int_total = float(df_mun_episodes["intensidade_acumulada_c_h"].sum()) if qtd_ep > 0 else 0.0
    maior_int = float(df_mun_episodes["intensidade_acumulada_c_h"].max()) if qtd_ep > 0 else 0.0

    st.html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Quantidade de Episódios</div>
                <div class="kpi-value kpi-crit">{fmt_int(qtd_ep)}</div>
                <div class="kpi-sub">Limiar ≥ {threshold_c:.1f} °C</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Maior Duração</div>
                <div class="kpi-value kpi-crit">{maior_dur} h</div>
                <div class="kpi-sub">Horas consecutivas</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Duração Média</div>
                <div class="kpi-value kpi-temp">{media_dur:.1f} h</div>
                <div class="kpi-sub">Por episódio</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Intensidade Acumulada</div>
                <div class="kpi-value kpi-crit">{int_total:.1f} °C·h</div>
                <div class="kpi-sub">Soma de (T − limiar)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Maior Intensidade (1 ep.)</div>
                <div class="kpi-value kpi-temp">{maior_int:.1f} °C·h</div>
                <div class="kpi-sub">Pico de severidade</div>
            </div>
        </div>
        """
    )

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        with st.container(border=True, key="card_ep_anual"):
            fig_anual_hc = make_subplots(specs=[[{"secondary_y": True}]])
            fig_anual_hc.add_trace(
                go.Bar(
                    x=df_mun_annual["ano"],
                    y=df_mun_annual["horas_criticas"],
                    name="Horas críticas",
                    marker_color=TEMP_ORANGE,
                ),
                secondary_y=False,
            )
            fig_anual_hc.add_trace(
                go.Scatter(
                    x=df_mun_annual["ano"],
                    y=df_mun_annual["qtd_episodios"],
                    name="Episódios",
                    mode="lines+markers",
                    line=dict(color=ALERT_RED, width=2.4),
                ),
                secondary_y=True,
            )
            fig_anual_hc.update_layout(
                title=f"Horas Críticas e Episódios por Ano ({months_short_label})",
                xaxis=dict(dtick=1),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_anual_hc.update_yaxes(title_text="Horas críticas", secondary_y=False)
            fig_anual_hc.update_yaxes(title_text="Episódios", secondary_y=True)
            st.plotly_chart(style_plotly(fig_anual_hc), width="stretch")

    with col_e2:
        with st.container(border=True, key="card_ep_int"):
            fig_anual_int = go.Figure(
                go.Bar(
                    x=df_mun_annual["ano"],
                    y=df_mun_annual["intensidade_acumulada_c_h"],
                    marker_color=ALERT_RED,
                    name="Intensidade acumulada (°C·h)",
                )
            )
            fig_anual_int.update_layout(
                title=f"Intensidade Acumulada Anual (°C·h) — {months_short_label}",
                xaxis=dict(title="Ano", dtick=1),
                yaxis_title="Intensidade (°C·h)",
            )
            st.plotly_chart(style_plotly(fig_anual_int), width="stretch")

    if qtd_ep == 0:
        with st.container(border=True, key="card_ep_vazio"):
            st.info(
                f"Nenhum episódio com temperatura ≥ {threshold_c:.1f} °C foi registrado em "
                f"{selected_mun} entre {ano_ini} e {ano_fim} nos meses selecionados ({months_long_label})."
            )
    else:
        col_e3, col_e4 = st.columns(2)
        with col_e3:
            with st.container(border=True, key="card_ep_timeline"):
                fig_ep = px.scatter(
                    df_mun_episodes,
                    x="inicio",
                    y="duracao_horas",
                    size="intensidade_acumulada_c_h",
                    color="temp_max_c",
                    color_continuous_scale="YlOrRd",
                    hover_data={
                        "ep_id": True,
                        "inicio": True,
                        "fim": True,
                        "duracao_horas": True,
                        "intensidade_acumulada_c_h": ":.2f",
                        "temp_max_c": ":.2f",
                        "thi_max": ":.2f",
                    },
                    title="Linha do Tempo dos Episódios (Duração vs Intensidade)",
                    labels={
                        "inicio": "Início do episódio",
                        "duracao_horas": "Duração (h)",
                        "intensidade_acumulada_c_h": "Intensidade (°C·h)",
                        "temp_max_c": "Temp. Máx (°C)",
                    },
                )
                st.plotly_chart(style_plotly(fig_ep), width="stretch")

        with col_e4:
            with st.container(border=True, key="card_ep_top"):
                top_eps = (
                    df_mun_episodes.sort_values(
                        ["intensidade_acumulada_c_h", "duracao_horas"], ascending=False
                    )
                    .head(10)
                    .copy()
                )
                top_eps["rotulo"] = top_eps["inicio"].dt.strftime("%d/%m/%Y %Hh")
                top_eps = top_eps.sort_values("intensidade_acumulada_c_h", ascending=True)
                fig_top = go.Figure(
                    go.Bar(
                        x=top_eps["intensidade_acumulada_c_h"],
                        y=top_eps["rotulo"],
                        orientation="h",
                        marker_color=TEMP_ORANGE,
                        text=top_eps["duracao_horas"].astype(str) + " h",
                        textposition="outside",
                    )
                )
                fig_top.update_layout(
                    title="Top 10 Episódios por Intensidade Acumulada (°C·h)",
                    xaxis_title="Intensidade (°C·h)",
                    yaxis_title="",
                    margin=dict(r=50),
                )
                st.plotly_chart(style_plotly(fig_top), width="stretch")

        with st.container(border=True, key="card_ep_tabela"):
            st.markdown(
                f'<div class="card-title">Registro detalhado dos episódios de calor — {selected_mun} ({months_short_label})</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                df_mun_episodes,
                width="stretch",
                hide_index=True,
                height=300,
                column_config={
                    "ep_id": st.column_config.NumberColumn("ID"),
                    "inicio": st.column_config.DatetimeColumn("Início", format="DD/MM/YYYY HH:mm"),
                    "fim": st.column_config.DatetimeColumn("Fim", format="DD/MM/YYYY HH:mm"),
                    "duracao_horas": st.column_config.NumberColumn("Duração (h)", format="%d"),
                    "intensidade_acumulada_c_h": st.column_config.NumberColumn(
                        "Intensidade (°C·h)", format="%.2f"
                    ),
                    "temp_max_c": st.column_config.NumberColumn("Temp. Máx (°C)", format="%.2f"),
                    "temp_media_c": st.column_config.NumberColumn("Temp. Média (°C)", format="%.2f"),
                    "thi_max": st.column_config.NumberColumn("THI Máx", format="%.2f"),
                },
            )
            st.download_button(
                label=f"⬇️ Baixar episódios de {selected_mun} (CSV)",
                data=to_csv_bytes(df_mun_episodes),
                file_name=f"episodios_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                key="dl_ep_mun",
            )

    # ==================================================================
    # SEÇÃO 3: COMPARAÇÃO ENTRE MUNICÍPIOS (RF07)
    # ==================================================================
    render_section_header(
        "Comparação entre municípios",
        f"Desempenho comparativo dos 16 municípios lindeiros entre {ano_ini} e {ano_fim} | Meses: {months_long_label} (limiar ≥ {threshold_c:.1f} °C).",
        with_divider=True,
    )

    if era5_clusters:
        clusters_txt = " | ".join([", ".join(grp) for grp in era5_clusters])
        st.info(
            "**Nota metodológica (Grade ERA5):** Municípios vizinhos podem compartilhar a mesma célula "
            "da grade ERA5 e apresentar séries climáticas idênticas. Grupos identificados: "
            f"**{clusters_txt}**."
        )

    metric_map = {
        "THI Médio": ("thi_medio", "THI Médio", PRIMARY_GREEN),
        "THI Máximo": ("thi_max", "THI Máximo", "#15803D"),
        "Temperatura Média (°C)": ("temp_media_c", "Temperatura Média (°C)", TEMP_ORANGE),
        "Temperatura Máxima (°C)": ("temp_max_c", "Temperatura Máxima (°C)", ALERT_RED),
        "Umidade Relativa Média (%)": ("umidade_media_pct", "Umidade Média (%)", HUMIDITY_BLUE),
        "Horas Críticas": ("horas_criticas", "Total de Horas Críticas", ALERT_RED),
        "Quantidade de Episódios": ("qtd_episodios", "Episódios de Calor", ALERT_RED),
        "Maior Duração de Episódio (h)": ("maior_duracao_h", "Maior Duração (h)", TEMP_ORANGE),
        "Intensidade Acumulada (°C·h)": ("intensidade_acumulada_c_h", "Intensidade Acumulada (°C·h)", ALERT_RED),
    }

    with st.container(border=True, key="card_comp_ctrl"):
        chosen_label = st.selectbox(
            "Indicador para o ranking comparativo",
            options=list(metric_map.keys()),
            key="sel_comp_metric",
        )
    col_rank, axis_label, bar_color = metric_map[chosen_label]

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        with st.container(border=True, key="card_comp_rank"):
            df_rank = df_summary_16.sort_values(col_rank, ascending=True).copy()
            df_rank["mun_label"] = df_rank["municipio"].astype(str) + " (" + df_rank["uf"].astype(str) + ")"
            df_rank["cor"] = np.where(
                df_rank["municipio"].astype(str) == selected_mun, PRIMARY_GREEN, "#94A3B8"
            )
            fig_rank = go.Figure(
                go.Bar(
                    x=df_rank[col_rank],
                    y=df_rank["mun_label"],
                    orientation="h",
                    marker_color=df_rank["cor"],
                    text=df_rank[col_rank].round(2),
                    textposition="outside",
                )
            )
            fig_rank.update_layout(
                title=f"Ranking — {chosen_label} (verde: {selected_mun})",
                xaxis_title=axis_label,
                yaxis_title="",
                margin=dict(r=55),
            )
            st.plotly_chart(style_plotly(fig_rank, height=460), width="stretch")

    with col_c2:
        with st.container(border=True, key="card_comp_tu"):
            fig_sc1 = px.scatter(
                df_summary_16,
                x="temp_media_c",
                y="umidade_media_pct",
                size="thi_medio",
                color="uf",
                color_discrete_map={"PR": PRIMARY_GREEN, "MS": TEMP_ORANGE},
                text="municipio",
                title="Temperatura Média vs Umidade Média (tamanho = THI Médio)",
                labels={
                    "temp_media_c": "Temperatura Média (°C)",
                    "umidade_media_pct": "Umidade Relativa Média (%)",
                    "thi_medio": "THI Médio",
                },
            )
            fig_sc1.update_traces(textposition="top center")
            st.plotly_chart(style_plotly(fig_sc1, height=460), width="stretch")

    col_c3, col_c4 = st.columns(2)
    with col_c3:
        with st.container(border=True, key="card_comp_hc"):
            fig_sc2 = px.scatter(
                df_summary_16,
                x="horas_criticas",
                y="intensidade_acumulada_c_h",
                size="qtd_episodios",
                color="uf",
                color_discrete_map={"PR": PRIMARY_GREEN, "MS": TEMP_ORANGE},
                text="municipio",
                title="Horas Críticas vs Intensidade Acumulada (tamanho = Episódios)",
                labels={
                    "horas_criticas": "Horas Críticas",
                    "intensidade_acumulada_c_h": "Intensidade Acumulada (°C·h)",
                    "qtd_episodios": "Episódios",
                },
            )
            fig_sc2.update_traces(textposition="top center")
            st.plotly_chart(style_plotly(fig_sc2, height=400), width="stretch")

    with col_c4:
        with st.container(border=True, key="card_comp_thi"):
            df_thi_comp = df_summary_16.sort_values("thi_medio", ascending=False).copy()
            fig_thi_16 = go.Figure()
            fig_thi_16.add_trace(
                go.Bar(
                    x=df_thi_comp["municipio"].astype(str),
                    y=df_thi_comp["thi_medio"],
                    name="THI Médio",
                    marker_color=PRIMARY_GREEN,
                )
            )
            fig_thi_16.add_trace(
                go.Scatter(
                    x=df_thi_comp["municipio"].astype(str),
                    y=df_thi_comp["thi_max"],
                    name="THI Máximo",
                    mode="lines+markers",
                    line=dict(color=ALERT_RED, width=2),
                )
            )
            fig_thi_16.update_layout(
                title="THI Médio e Máximo nos 16 Municípios",
                xaxis_tickangle=-35,
                yaxis_title="THI",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(style_plotly(fig_thi_16, height=400), width="stretch")

    with st.container(border=True, key="card_comp_tabela"):
        st.markdown(
            f'<div class="card-title">Tabela comparativa dos 16 municípios ({months_short_label})</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            df_summary_16,
            width="stretch",
            hide_index=True,
            column_config={
                "temp_media_c": st.column_config.NumberColumn("Temp. Média (°C)", format="%.2f"),
                "temp_max_c": st.column_config.NumberColumn("Temp. Máx (°C)", format="%.2f"),
                "temp_min_c": st.column_config.NumberColumn("Temp. Mín (°C)", format="%.2f"),
                "umidade_media_pct": st.column_config.NumberColumn("UR Média (%)", format="%.1f"),
                "thi_medio": st.column_config.NumberColumn("THI Médio", format="%.2f"),
                "thi_max": st.column_config.NumberColumn("THI Máx", format="%.2f"),
                "horas_criticas": st.column_config.NumberColumn("Horas Críticas", format="%d"),
                "pct_horas_criticas": st.column_config.NumberColumn("% Críticas", format="%.2f%%"),
                "qtd_episodios": st.column_config.NumberColumn("Episódios", format="%d"),
                "maior_duracao_h": st.column_config.NumberColumn("Maior Dur. (h)", format="%d"),
                "duracao_media_h": st.column_config.NumberColumn("Dur. Média (h)", format="%.1f"),
                "intensidade_acumulada_c_h": st.column_config.NumberColumn(
                    "Intensidade (°C·h)", format="%.2f"
                ),
            },
        )
        st.download_button(
            label="⬇️ Baixar comparativo dos 16 municípios (CSV)",
            data=to_csv_bytes(df_summary_16),
            file_name=f"comparativo_16_municipios_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
            mime="text/csv",
            key="dl_comp_16",
        )

    # ==================================================================
    # SEÇÃO 4: EVOLUÇÃO DO EFETIVO AVÍCOLA (RF08)
    # ==================================================================
    render_section_header(
        "Evolução do efetivo avícola",
        "Análise exploratória do efetivo anual de galináceos (PPM/IBGE) em conjunto com indicadores climáticos.",
        with_divider=True,
    )

    st.warning(
        "**Aviso Metodológico Obrigatório:** Os dados da PPM/IBGE correspondem ao **efetivo anual de galináceos** "
        "(estoque estimado de aves), **não representando volume de produção**. A comparação com variáveis "
        "climáticas é **estritamente exploratória e descritiva**, sem estabelecer relação de causa e efeito."
    )

    st.info(
        f"**Sobre o filtro de meses ({months_long_label}):** O **efetivo de galináceos (PPM/IBGE) é anual**, "
        "portanto seus valores **não mudam** conforme os meses selecionados. Apenas os **indicadores climáticos** "
        "exibidos nos gráficos, tabelas e exportação abaixo consideram os meses escolhidos."
    )

    df_ibge_period = df_ibge.loc[(df_ibge["ano"] >= ano_ini) & (df_ibge["ano"] <= ano_fim)].copy()
    df_ibge_period["ano"] = df_ibge_period["ano"].astype("int64")
    df_annual_merge = df_annual_all.copy()
    df_annual_merge["ano"] = df_annual_merge["ano"].astype("int64")

    df_joined_all = df_annual_merge.merge(
        df_ibge_period[["codigo_ibge", "municipio", "uf", "ano", "efetivo_galinaceos", "variacao_pct_ano"]],
        on=["municipio", "uf", "ano"],
        how="outer",
    ).sort_values(["municipio", "ano"])

    climate_ind_options = {
        "THI médio": "thi_medio",
        "THI máximo": "thi_max",
        "Temperatura média (°C)": "temp_media_c",
        "Temperatura máxima (°C)": "temp_max_c",
        "Umidade relativa média (%)": "umidade_media_pct",
        f"Horas críticas (≥ {threshold_c:.1f} °C)": "horas_criticas",
        "Quantidade de episódios": "qtd_episodios",
        "Intensidade acumulada (°C·h)": "intensidade_acumulada_c_h",
    }

    with st.container(border=True, key="card_ibge_ctrl"):
        ic1, ic2 = st.columns(2)
        with ic1:
            view_scope = st.radio(
                "Escopo da visualização",
                options=[f"Município selecionado ({selected_mun})", "Agregado dos 16 municípios"],
                horizontal=True,
                key="rad_ibge_scope",
            )
        with ic2:
            chosen_clim_label = st.selectbox(
                "Indicador climático para comparação",
                options=list(climate_ind_options.keys()),
                key="sel_ibge_clim",
            )
    chosen_clim_col = climate_ind_options[chosen_clim_label]

    if view_scope.startswith("Município"):
        df_av = df_joined_all.loc[df_joined_all["municipio"] == selected_mun].copy()
        title_suffix = f"{selected_mun} ({selected_uf})"
    else:
        df_av = (
            df_joined_all.groupby("ano", as_index=False)
            .agg(
                efetivo_galinaceos=("efetivo_galinaceos", "sum"),
                temp_media_c=("temp_media_c", "mean"),
                temp_max_c=("temp_max_c", "max"),
                umidade_media_pct=("umidade_media_pct", "mean"),
                thi_medio=("thi_medio", "mean"),
                thi_max=("thi_max", "max"),
                horas_criticas=("horas_criticas", "sum"),
                qtd_episodios=("qtd_episodios", "sum"),
                intensidade_acumulada_c_h=("intensidade_acumulada_c_h", "sum"),
            )
            .sort_values("ano")
        )
        df_av["variacao_pct_ano"] = df_av["efetivo_galinaceos"].pct_change() * 100.0
        title_suffix = "Total / Média dos 16 Municípios"

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        with st.container(border=True, key="card_ibge_evol"):
            fig_av1 = make_subplots(specs=[[{"secondary_y": True}]])
            fig_av1.add_trace(
                go.Bar(
                    x=df_av["ano"],
                    y=df_av["efetivo_galinaceos"],
                    name="Efetivo (cabeças)",
                    marker_color=PRIMARY_GREEN,
                    opacity=0.85,
                ),
                secondary_y=False,
            )
            fig_av1.add_trace(
                go.Scatter(
                    x=df_av["ano"],
                    y=df_av[chosen_clim_col],
                    name=f"{chosen_clim_label} ({months_short_label})",
                    mode="lines+markers",
                    line=dict(color=TEMP_ORANGE, width=2.5),
                ),
                secondary_y=True,
            )
            fig_av1.update_layout(
                title=f"Efetivo Anual vs {chosen_clim_label} ({title_suffix})",
                xaxis=dict(title="Ano", dtick=1),
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_av1.update_yaxes(title_text="Efetivo (cabeças)", secondary_y=False)
            fig_av1.update_yaxes(title_text=chosen_clim_label, secondary_y=True)
            st.plotly_chart(style_plotly(fig_av1), width="stretch")

    with col_a2:
        with st.container(border=True, key="card_ibge_var"):
            var_colors = np.where(df_av["variacao_pct_ano"].fillna(0) >= 0, GREEN_ACCENT, ALERT_RED)
            fig_var = go.Figure(
                go.Bar(
                    x=df_av["ano"],
                    y=df_av["variacao_pct_ano"],
                    marker_color=var_colors,
                    text=df_av["variacao_pct_ano"].round(2),
                    textposition="outside",
                )
            )
            fig_var.add_hline(y=0, line_color="#475569", line_width=1)
            fig_var.update_layout(
                title=f"Variação Percentual Anual do Efetivo (%) — {title_suffix}",
                xaxis=dict(title="Ano", dtick=1),
                yaxis_title="Variação (%)",
            )
            st.plotly_chart(style_plotly(fig_var), width="stretch")

    col_a3, col_a4 = st.columns(2)
    with col_a3:
        with st.container(border=True, key="card_ibge_disp"):
            df_corr = df_av.dropna(subset=[chosen_clim_col, "efetivo_galinaceos"])
            corr_val = (
                df_corr[chosen_clim_col].corr(df_corr["efetivo_galinaceos"])
                if len(df_corr) >= 3
                and df_corr[chosen_clim_col].std() > 0
                and df_corr["efetivo_galinaceos"].std() > 0
                else np.nan
            )
            corr_txt = f" (r descritivo = {corr_val:.3f})" if np.isfinite(corr_val) else ""
            fig_disp = px.scatter(
                df_corr,
                x=chosen_clim_col,
                y="efetivo_galinaceos",
                text="ano",
                title=f"Dispersão Exploratória — Sem Causalidade{corr_txt}",
                labels={
                    chosen_clim_col: f"{chosen_clim_label} ({months_short_label})",
                    "efetivo_galinaceos": "Efetivo de galináceos (cabeças)",
                },
            )
            fig_disp.update_traces(textposition="top center", marker=dict(size=10, color=PRIMARY_GREEN))
            st.plotly_chart(style_plotly(fig_disp), width="stretch")

    with col_a4:
        with st.container(border=True, key="card_ibge_tabela"):
            st.markdown(
                f'<div class="card-title">Base anual integrada — {title_suffix} (clima: {months_short_label})</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                df_av,
                width="stretch",
                hide_index=True,
                height=305,
                column_config={
                    "efetivo_galinaceos": st.column_config.NumberColumn("Efetivo (cabeças)", format="%d"),
                    "variacao_pct_ano": st.column_config.NumberColumn("Variação (%)", format="%.2f%%"),
                    "temp_media_c": st.column_config.NumberColumn("Temp. Média (°C)", format="%.2f"),
                    "temp_max_c": st.column_config.NumberColumn("Temp. Máx (°C)", format="%.2f"),
                    "umidade_media_pct": st.column_config.NumberColumn("UR Média (%)", format="%.1f"),
                    "thi_medio": st.column_config.NumberColumn("THI Médio", format="%.2f"),
                    "thi_max": st.column_config.NumberColumn("THI Máx", format="%.2f"),
                    "intensidade_acumulada_c_h": st.column_config.NumberColumn("Intensidade (°C·h)", format="%.2f"),
                },
            )
            st.download_button(
                label="⬇️ Baixar base anual Clima + IBGE (CSV)",
                data=to_csv_bytes(df_joined_all),
                file_name=f"base_anual_clima_ibge_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                key="dl_ibge_all",
            )

    # ==================================================================
    # SEÇÃO 5: SIMULADOR (RF09)
    # ==================================================================
    render_section_header(
        "Simulador",
        "Cálculo pontual da temperatura de bulbo úmido (Stull, 2011) e do THI (0,85·T + 0,15·Tbu) com validação de entradas.",
        with_divider=True,
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        with st.container(border=True, key="card_sim_inputs"):
            st.markdown('<div class="card-title">Parâmetros de entrada</div>', unsafe_allow_html=True)
            s_in1, s_in2 = st.columns(2)
            with s_in1:
                sim_t = st.number_input(
                    "Temperatura do ar — T (°C)",
                    value=32.0,
                    step=0.5,
                    format="%.2f",
                    key="sim_t",
                )
            with s_in2:
                sim_ur = st.number_input(
                    "Umidade relativa — UR (%)",
                    value=60.0,
                    step=1.0,
                    format="%.1f",
                    key="sim_ur",
                )
            use_press = st.checkbox("Informar pressão atmosférica (opcional)", value=False, key="sim_use_p")
            sim_press = (
                st.number_input(
                    "Pressão atmosférica (hPa)",
                    value=1013.25,
                    step=1.0,
                    format="%.2f",
                    key="sim_press",
                )
                if use_press
                else None
            )

            is_valid, val_errors, val_warnings = validate_simulator_inputs(
                sim_t, sim_ur, use_press, sim_press
            )
            for err in val_errors:
                st.error(err)
            for warn in val_warnings:
                st.warning(warn)

            if is_valid:
                sim_tbu = float(stull_wet_bulb(sim_t, sim_ur))
                sim_thi = float(compute_thi(sim_t, sim_tbu))
                dep_psicro = sim_t - sim_tbu
                cond_texto = f"≥ {threshold_c:.1f} °C (Crítica)" if sim_t >= threshold_c else f"< {threshold_c:.1f} °C (Normal)"

                st.html(
                    f"""
                    <div class="kpi-grid" style="margin-top: 0.9rem; margin-bottom: 0.4rem;">
                        <div class="kpi-card">
                            <div class="kpi-label">Bulbo Úmido (Tbu)</div>
                            <div class="kpi-value kpi-hum">{sim_tbu:.2f} °C</div>
                            <div class="kpi-sub">Stull (2011)</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">THI Simulado</div>
                            <div class="kpi-value kpi-thi">{sim_thi:.2f}</div>
                            <div class="kpi-sub">0,85·T + 0,15·Tbu</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Depressão (T − Tbu)</div>
                            <div class="kpi-value kpi-temp">{dep_psicro:.2f} °C</div>
                            <div class="kpi-sub">{cond_texto}</div>
                        </div>
                    </div>
                    """
                )
                if use_press and sim_press is not None:
                    st.caption(
                        f"Pressão informada: {sim_press:.2f} hPa (diferença de {sim_press - 1013.25:+.2f} hPa "
                        "sobre 1013,25 hPa). A fórmula de Stull (2011) utiliza apenas T e UR."
                    )

    with col_s2:
        with st.container(border=True, key="card_sim_chart"):
            t_grid = np.linspace(15.0, 45.0, 61)
            ur_grid = np.linspace(10.0, 100.0, 46)
            TT, UU = np.meshgrid(t_grid, ur_grid)
            THI_grid = compute_thi(TT, stull_wet_bulb(TT, UU))

            fig_sim = go.Figure()
            fig_sim.add_trace(
                go.Contour(
                    x=t_grid,
                    y=ur_grid,
                    z=THI_grid,
                    colorscale="YlOrRd",
                    contours=dict(showlabels=True),
                    colorbar=dict(title="THI"),
                )
            )
            if is_valid and 15.0 <= sim_t <= 45.0 and 10.0 <= sim_ur <= 100.0:
                fig_sim.add_trace(
                    go.Scatter(
                        x=[sim_t],
                        y=[sim_ur],
                        mode="markers+text",
                        marker=dict(size=12, color=PRIMARY_GREEN, line=dict(color="white", width=2)),
                        text=[f"THI = {sim_thi:.2f}"],
                        textposition="top center",
                        name="Simulação",
                    )
                )
            fig_sim.update_layout(
                title="Mapa de Contorno do THI (Temperatura vs Umidade)",
                xaxis_title="Temperatura (°C)",
                yaxis_title="Umidade Relativa (%)",
            )
            st.plotly_chart(style_plotly(fig_sim, height=390), width="stretch")

    # ==================================================================
    # SEÇÃO 6: EXPORTAÇÃO (RF10)
    # ==================================================================
    render_section_header(
        "Exportação",
        f"Download em CSV (UTF-8 com BOM, compatível com Excel) dos dados filtrados ({ano_ini}–{ano_fim} | {months_long_label}).",
        with_divider=True,
    )

    df_daily_mun = build_aggregated_series(df_mun_hourly, "Diária")
    df_monthly_mun = build_aggregated_series(df_mun_hourly, "Mensal")

    ex1, ex2 = st.columns(2)
    with ex1:
        with st.container(border=True, key="card_exp_mun"):
            st.markdown(
                f'<div class="card-title">Município selecionado: {selected_mun} ({ano_ini}–{ano_fim} | {months_short_label})</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                label=f"⬇️ Dados horários filtrados ({fmt_int(len(df_mun_hourly))} linhas)",
                data=to_csv_bytes(df_mun_hourly),
                file_name=f"clima_horario_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_hor",
            )
            st.download_button(
                label=f"⬇️ Série diária agregada ({fmt_int(len(df_daily_mun))} linhas)",
                data=to_csv_bytes(df_daily_mun),
                file_name=f"clima_diario_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_dia",
            )
            st.download_button(
                label=f"⬇️ Série mensal agregada ({fmt_int(len(df_monthly_mun))} linhas)",
                data=to_csv_bytes(df_monthly_mun),
                file_name=f"clima_mensal_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_mes",
            )
            st.download_button(
                label=f"⬇️ Episódios de calor — {selected_mun} ({len(df_mun_episodes)} ep.)",
                data=to_csv_bytes(df_mun_episodes),
                file_name=f"episodios_{selected_mun}_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_ep_mun",
            )

    with ex2:
        with st.container(border=True, key="card_exp_all"):
            st.markdown(
                f'<div class="card-title">Consolidado dos 16 municípios ({ano_ini}–{ano_fim} | {months_short_label} | limiar {threshold_c:.1f} °C)</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                label="⬇️ Comparativo consolidado dos 16 municípios",
                data=to_csv_bytes(df_summary_16),
                file_name=f"comparativo_16_municipios_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_comp16",
            )
            st.download_button(
                label=f"⬇️ Todos os episódios dos 16 municípios ({len(df_episodes_all)} ep.)",
                data=to_csv_bytes(df_episodes_all),
                file_name=f"episodios_16_municipios_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_ep16",
            )
            st.download_button(
                label="⬇️ Base anual integrada (Clima + Efetivo IBGE)",
                data=to_csv_bytes(df_joined_all),
                file_name=f"base_anual_clima_ibge_{ano_ini}_{ano_fim}_{months_slug}_limiar_{threshold_c:.1f}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exp_ibge",
            )

    # ================= RODAPÉ CENTRALIZADO =================
    st.html(
        """
        <div class="app-footer">
            <strong>Fonte dos dados:</strong> Dados climáticos horários da reanálise <strong>ERA5 / Open-Meteo</strong> (2019–2025)
            e efetivo anual de galináceos da Pesquisa da Pecuária Municipal — <strong>PPM / IBGE</strong>.<br>
            Municípios lindeiros ao Lago de Itaipu (PR e MS) &bull; Aplicação acadêmica para Trabalho de Conclusão de Curso (TCC).
        </div>
        """
    )


if __name__ == "__main__":
    main()
