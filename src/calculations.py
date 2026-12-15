from __future__ import annotations

import numpy as np
import pandas as pd


def stull_wet_bulb(
    temp_c: float | np.ndarray | pd.Series,
    rh_pct: float | np.ndarray | pd.Series,
) -> float | np.ndarray | pd.Series:
    """
    Calcula a temperatura de bulbo úmido (°C) pela fórmula empírica de Stull (2011),
    válida para pressão ao nível do mar (~1013,25 hPa), T em [-20, 50] °C e UR em [5, 99] %.
    """
    rh_safe = np.clip(rh_pct, 0.0, 100.0)
    term1 = temp_c * np.arctan(0.151977 * np.sqrt(rh_safe + 8.313659))
    term2 = np.arctan(temp_c + rh_safe)
    term3 = -np.arctan(rh_safe - 1.676331)
    term4 = 0.00391838 * np.power(rh_safe, 1.5) * np.arctan(0.023101 * rh_safe)
    return term1 + term2 + term3 + term4 - 4.686035


def compute_thi(
    temp_c: float | np.ndarray | pd.Series,
    wet_bulb_c: float | np.ndarray | pd.Series,
) -> float | np.ndarray | pd.Series:
    """Calcula o THI contínuo conforme metodologia: THI = 0,85*T + 0,15*Tbu."""
    return 0.85 * temp_c + 0.15 * wet_bulb_c


def validate_simulator_inputs(
    temp_c: float,
    rh_pct: float,
    use_pressure: bool = False,
    pressure_hpa: float | None = None,
) -> tuple[bool, list[str], list[str]]:
    """
    Valida as entradas do simulador (RF09).
    Retorna (valido, lista_erros, lista_avisos).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if temp_c is None or not np.isfinite(temp_c):
        errors.append("Informe um valor numérico válido para a temperatura (°C).")
    elif temp_c < -50.0 or temp_c > 60.0:
        errors.append("Temperatura fora dos limites físicos aceitos (-50 °C a 60 °C).")
    elif temp_c < -20.0 or temp_c > 50.0:
        warnings.append(
            "Temperatura fora da faixa de calibração recomendada por Stull (2011): -20 °C a 50 °C."
        )

    if rh_pct is None or not np.isfinite(rh_pct):
        errors.append("Informe um valor numérico válido para a umidade relativa (%).")
    elif rh_pct <= 0.0 or rh_pct > 100.0:
        errors.append("A umidade relativa deve estar entre > 0% e 100%.")
    elif rh_pct < 5.0 or rh_pct > 99.0:
        warnings.append(
            "Umidade relativa fora da faixa recomendada por Stull (2011): 5% a 99%."
        )

    if not errors and temp_c < 0.0 and rh_pct < 20.0:
        warnings.append(
            "Combinação de baixa temperatura e baixa umidade pode gerar erro maior na equação de Stull (2011)."
        )

    if use_pressure:
        if pressure_hpa is None or not np.isfinite(pressure_hpa):
            errors.append("Informe um valor numérico válido para a pressão atmosférica (hPa).")
        elif pressure_hpa < 300.0 or pressure_hpa > 1100.0:
            errors.append("Pressão atmosférica fora dos limites físicos aceitos (300 hPa a 1100 hPa).")
        elif abs(pressure_hpa - 1013.25) > 50.0:
            warnings.append(
                "A fórmula de Stull (2011) assume pressão padrão ao nível do mar (1013,25 hPa); "
                "pressões muito distantes desse padrão podem introduzir pequeno desvio no bulbo úmido."
            )

    return len(errors) == 0, errors, warnings


def identify_heat_episodes(df_hourly: pd.DataFrame, threshold_c: float) -> pd.DataFrame:
    """
    Identifica episódios de calor: sequências de horas críticas consecutivas (passo de 1h)
    no mesmo município. Intensidade = soma de (T - limiar) nas horas do episódio.
    Espera df_hourly ordenado por ['municipio', 'data_hora'].
    """
    cols = [
        "ep_id",
        "municipio",
        "uf",
        "ano",
        "inicio",
        "fim",
        "duracao_horas",
        "intensidade_acumulada_c_h",
        "temp_max_c",
        "temp_media_c",
        "thi_max",
    ]
    if df_hourly.empty:
        return pd.DataFrame(columns=cols)

    crit = df_hourly.loc[df_hourly["temperatura_c"] >= threshold_c].copy()
    if crit.empty:
        return pd.DataFrame(columns=cols)

    mun_str = crit["municipio"].astype(str)
    same_mun = mun_str == mun_str.shift(1)
    diff_1h = (crit["data_hora"] - crit["data_hora"].shift(1)) == pd.Timedelta(hours=1)
    crit["_ep_id"] = (~(same_mun & diff_1h)).cumsum()
    crit["_excesso"] = (crit["temperatura_c"] - threshold_c).astype("float64")

    episodes = (
        crit.groupby("_ep_id", as_index=False, sort=False)
        .agg(
            municipio=("municipio", "first"),
            uf=("uf", "first"),
            inicio=("data_hora", "min"),
            fim=("data_hora", "max"),
            duracao_horas=("data_hora", "count"),
            intensidade_acumulada_c_h=("_excesso", "sum"),
            temp_max_c=("temperatura_c", "max"),
            temp_media_c=("temperatura_c", "mean"),
            thi_max=("thi_continuo", "max"),
        )
    )
    episodes["ano"] = episodes["inicio"].dt.year.astype("int16")
    episodes = episodes.sort_values(["municipio", "inicio"]).reset_index(drop=True)
    episodes.insert(0, "ep_id", np.arange(1, len(episodes) + 1))

    return episodes[cols]


def summarize_municipalities(
    df_hourly: pd.DataFrame,
    df_episodes: pd.DataFrame,
    threshold_c: float,
) -> pd.DataFrame:
    """Consolida indicadores climáticos, horas críticas e episódios para os 16 municípios."""
    base = (
        df_hourly.assign(_crit=df_hourly["temperatura_c"] >= threshold_c)
        .groupby(["municipio", "uf"], observed=True, as_index=False)
        .agg(
            total_horas=("data_hora", "count"),
            temp_media_c=("temperatura_c", "mean"),
            temp_max_c=("temperatura_c", "max"),
            temp_min_c=("temperatura_c", "min"),
            umidade_media_pct=("umidade_pct", "mean"),
            thi_medio=("thi_continuo", "mean"),
            thi_max=("thi_continuo", "max"),
            horas_criticas=("_crit", "sum"),
        )
    )
    base["pct_horas_criticas"] = np.where(
        base["total_horas"] > 0,
        (base["horas_criticas"] / base["total_horas"]) * 100.0,
        0.0,
    )

    if not df_episodes.empty:
        ep_agg = (
            df_episodes.groupby(["municipio", "uf"], observed=True, as_index=False)
            .agg(
                qtd_episodios=("ep_id", "count"),
                maior_duracao_h=("duracao_horas", "max"),
                duracao_media_h=("duracao_horas", "mean"),
                intensidade_acumulada_c_h=("intensidade_acumulada_c_h", "sum"),
            )
        )
        merged = base.merge(ep_agg, on=["municipio", "uf"], how="left")
    else:
        merged = base.copy()
        merged["qtd_episodios"] = 0
        merged["maior_duracao_h"] = 0
        merged["duracao_media_h"] = 0.0
        merged["intensidade_acumulada_c_h"] = 0.0

    for col in ["qtd_episodios", "maior_duracao_h"]:
        merged[col] = merged[col].fillna(0).astype("int64")
    for col in ["duracao_media_h", "intensidade_acumulada_c_h"]:
        merged[col] = merged[col].fillna(0.0).astype("float64")

    return merged.sort_values("thi_medio", ascending=False).reset_index(drop=True)


def detect_era5_clusters(df_hourly: pd.DataFrame) -> list[list[str]]:
    """
    Detecta automaticamente grupos de municípios que compartilham exatamente
    os mesmos valores climáticos (mesma célula da grade ERA5).
    """
    stats = (
        df_hourly.groupby("municipio", observed=True)
        .agg(
            t_mean=("temperatura_c", "mean"),
            t_std=("temperatura_c", "std"),
            t_max=("temperatura_c", "max"),
            u_mean=("umidade_pct", "mean"),
            u_std=("umidade_pct", "std"),
        )
        .round(5)
    )
    stats["sig"] = (
        stats["t_mean"].astype(str)
        + "|"
        + stats["t_std"].astype(str)
        + "|"
        + stats["t_max"].astype(str)
        + "|"
        + stats["u_mean"].astype(str)
        + "|"
        + stats["u_std"].astype(str)
    )
    clusters: list[list[str]] = []
    for _, grp in stats.groupby("sig"):
        if len(grp) > 1:
            clusters.append(sorted(grp.index.astype(str).tolist()))
    return sorted(clusters, key=lambda g: g[0])
