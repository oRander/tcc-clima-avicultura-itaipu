from pathlib import Path
import pandas as pd
from src.calculations import compute_thi, stull_wet_bulb

data_dir = Path("data")
csv_path = data_dir / "clima_horario_com_indices.csv"
parquet_path = data_dir / "clima_horario_com_indices.parquet"

cols_desejadas = {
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

header = pd.read_csv(csv_path, nrows=0).columns.tolist()
usecols = [c for c in header if c in cols_desejadas]

dtypes = {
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
active_dtypes = {k: v for k, v in dtypes.items() if k in usecols}

print("Lendo CSV original...")
df = pd.read_csv(csv_path, usecols=usecols, dtype=active_dtypes)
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
    df["bulbo_umido_estimado_c"] = stull_wet_bulb(df["temperatura_c"], df["umidade_pct"]).astype("float32")
if "thi_continuo" not in df.columns or df["thi_continuo"].isna().any():
    df["thi_continuo"] = compute_thi(df["temperatura_c"], df["bulbo_umido_estimado_c"]).astype("float32")

df = df.sort_values(["municipio", "data_hora"]).reset_index(drop=True)

print("Salvando Parquet comprimido...")
df.to_parquet(parquet_path, index=False, compression="zstd")

csv_mb = csv_path.stat().st_size / (1024 * 1024)
pq_mb = parquet_path.stat().st_size / (1024 * 1024)
print(f"Concluído! CSV: {csv_mb:.1f} MB -> Parquet: {pq_mb:.1f} MB")
