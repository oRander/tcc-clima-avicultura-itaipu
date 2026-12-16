from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.calculations import (
    compute_thi,
    detect_era5_clusters,
    identify_heat_episodes,
    stull_wet_bulb,
    summarize_municipalities,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

HOURLY_REQUIRED_COLS = {
    "municipio",
    "uf",
    "data_hora",
    "temperatura_c",
    "umidade_pct",
    "pressao_hpa",
    "ano",
    "mes",
    "hora",
    "bulbo_umido_estimado_c",
    "thi_continuo",
}


def get_data_dir() -> Path:
    if DATA_DIR.exists():
        return DATA_DIR
    return Path.cwd() / "data"


@st.cache_data(show_spinner="Carregando base climática horária...")
def load_hourly_climate() -> pd.DataFrame:
    data_dir = get_data_dir()
    parquet_path = data_dir / "clima_horario_com_indices.parquet"
    csv_gz_path = data_dir / "clima_horario_com_indices.csv.gz"
    csv_path = data_dir / "clima_horario_com_indices.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        if not pd.api.types.is_datetime64_any_dtype(df["data_hora"]):
            df["data_hora"] = pd.to_datetime(df["data_hora"], errors="coerce")
        df["municipio"] = df["municipio"].astype(str).str.strip().astype("category")
        df["uf"] = df["uf"].astype(str).str.strip().astype("category")
        return df

    source_path = csv_gz_path if csv_gz_path.exists() else csv_path
    if not source_path.exists():
        raise FileNotFoundError(
            f"Base climática não encontrada em {data_dir}. "
            "Esperado: clima_horario_com_indices.parquet ou clima_horario_com_indices.csv."
        )

    header = pd.read_csv(source_path, nrows=0).columns.tolist()
    usecols = [c for c in header if c in HOURLY_REQUIRED_COLS]

    dtype_map = {
        "municipio": "string",
        "uf": "string",
        "temperatura_c": "float32",
        "umidade_pct": "float32",
        "pressao_hpa": "float32",
        "ano": "int16",
        "mes": "int8",
        "hora": "int8",
        "bulbo_umido_estimado_c": "float32",
        "thi_continuo": "float32",
    }
    active_dtypes = {k: v for k, v in dtype_map.items() if k in usecols}

    df = pd.read_csv(source_path, usecols=usecols, dtype=active_dtypes)
    df["data_hora"] = pd.to_datetime(df["data_hora"], errors="coerce")
    df = df.dropna(subset=["data_hora", "temperatura_c", "umidade_pct"]).copy()

    df["municipio"] = df["municipio"].str.strip().astype("category")
    df["uf"] = df["uf"].str.strip().astype("category")

    if "ano" not in df.columns:
        df["ano"] = df["data_hora"].dt.year.astype("int16")
    if "mes" not in df.columns:
        df["mes"] = df["data_hora"].dt.month.astype("int8")
    if "hora" not in df.columns:
        df["hora"] = df["data_hora"].dt.hour.astype("int8")

    if "bulbo_umido_estimado_c" not in df.columns or df["bulbo_umido_estimado_c"].isna().any():
        df["bulbo_umido_estimado_c"] = stull_wet_bulb(
            df["temperatura_c"], df["umidade_pct"]
        ).astype("float32")

    if "thi_continuo" not in df.columns or df["thi_continuo"].isna().any():
        df["thi_continuo"] = compute_thi(
            df["temperatura_c"], df["bulbo_umido_estimado_c"]
        ).astype("float32")

    df = df.sort_values(["municipio", "data_hora"]).reset_index(drop=True)
    return df


@st.cache_data(show_spinner="Carregando dados da PPM/IBGE...")
def load_ibge_poultry() -> pd.DataFrame:
    path = get_data_dir() / "ibge_efetivo_anual.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. Coloque os CSVs dentro da pasta data/."
        )

    df = pd.read_csv(path)
    df["municipio"] = df["municipio"].astype(str).str.strip()
    df["uf"] = df["uf"].astype(str).str.strip()
    df["ano"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
    df["efetivo_galinaceos"] = pd.to_numeric(df["efetivo_galinaceos"], errors="coerce")
    df["variacao_pct_ano"] = pd.to_numeric(df["variacao_pct_ano"], errors="coerce")
    return df.dropna(subset=["ano"]).sort_values(["municipio", "ano"]).reset_index(drop=True)


@st.cache_data
def get_era5_clusters(_df_hourly: pd.DataFrame) -> list[list[str]]:
    return detect_era5_clusters(_df_hourly)


@st.cache_data(max_entries=5, show_spinner="Calculando episódios e comparativo municipal...")
def get_period_analysis(
    _df_hourly: pd.DataFrame,
    ano_ini: int,
    ano_fim: int,
    selected_months: tuple[int, ...],
    threshold_c: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not selected_months:
        empty_ep = identify_heat_episodes(_df_hourly.iloc[0:0], threshold_c=threshold_c)
        empty_sum = summarize_municipalities(
            _df_hourly.iloc[0:0], empty_ep, threshold_c=threshold_c
        )
        return empty_ep, empty_sum

    mask = (
        (_df_hourly["ano"] >= ano_ini)
        & (_df_hourly["ano"] <= ano_fim)
        & (_df_hourly["mes"].isin(selected_months))
    )
    df_period = _df_hourly.loc[mask]
    episodes = identify_heat_episodes(df_period, threshold_c=threshold_c)
    summary = summarize_municipalities(df_period, episodes, threshold_c=threshold_c)
    return episodes, summary


@st.cache_data(max_entries=5)
def get_annual_climate_by_municipality(
    _df_hourly: pd.DataFrame,
    _df_episodes_period: pd.DataFrame,
    ano_ini: int,
    ano_fim: int,
    selected_months: tuple[int, ...],
    threshold_c: float,
) -> pd.DataFrame:
    mask = (
        (_df_hourly["ano"] >= ano_ini)
        & (_df_hourly["ano"] <= ano_fim)
        & (_df_hourly["mes"].isin(selected_months))
    )
    df_p = _df_hourly.loc[mask]
    df_p = df_p.assign(_crit=df_p["temperatura_c"] >= threshold_c)

    annual = (
        df_p.groupby(["municipio", "uf", "ano"], observed=True, as_index=False)
        .agg(
            temp_media_c=("temperatura_c", "mean"),
            temp_max_c=("temperatura_c", "max"),
            umidade_media_pct=("umidade_pct", "mean"),
            thi_medio=("thi_continuo", "mean"),
            thi_max=("thi_continuo", "max"),
            horas_criticas=("_crit", "sum"),
        )
    )
    annual["municipio"] = annual["municipio"].astype(str)
    annual["uf"] = annual["uf"].astype(str)

    if not _df_episodes_period.empty:
        ep_yr = (
            _df_episodes_period.assign(municipio=_df_episodes_period["municipio"].astype(str))
            .groupby(["municipio", "ano"], as_index=False)
            .agg(
                qtd_episodios=("ep_id", "count"),
                maior_duracao_h=("duracao_horas", "max"),
                intensidade_acumulada_c_h=("intensidade_acumulada_c_h", "sum"),
            )
        )
        annual = annual.merge(ep_yr, on=["municipio", "ano"], how="left")
    else:
        annual["qtd_episodios"] = 0
        annual["maior_duracao_h"] = 0
        annual["intensidade_acumulada_c_h"] = 0.0

    for col in ["qtd_episodios", "maior_duracao_h"]:
        annual[col] = annual[col].fillna(0).astype("int64")
    annual["intensidade_acumulada_c_h"] = annual["intensidade_acumulada_c_h"].fillna(0.0)
    return annual.sort_values(["municipio", "ano"]).reset_index(drop=True)
