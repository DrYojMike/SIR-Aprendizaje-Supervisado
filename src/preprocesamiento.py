"""Carga y valida el dataset antes del entrenamiento."""
from pathlib import Path
import pandas as pd

VARIABLES = ["pasajeros_dia", "pasajeros_hora_pico",
             "conexiones", "tiempo_espera_min"]
OBJETIVO = "nivel_congestion"
COLUMNAS = ["estacion", *VARIABLES, OBJETIVO, "origen_dato"]


def cargar_datos(ruta):
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta}")
    df = pd.read_csv(ruta)
    if df.empty:
        raise ValueError("El dataset está vacío.")
    faltantes = set(COLUMNAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas: {sorted(faltantes)}")
    if df[COLUMNAS].isnull().any().any():
        raise ValueError("Hay valores nulos.")
    for col in VARIABLES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"{col} debe ser numérica.")
        if (df[col] < 0).any():
            raise ValueError(f"{col} no puede contener negativos.")
    permitidas = {"BAJA", "MEDIA", "ALTA"}
    if not set(df[OBJETIVO].unique()).issubset(permitidas):
        raise ValueError("Hay etiquetas de congestión no reconocidas.")
    if len(df) < 10:
        raise ValueError("Se requieren al menos 10 registros.")
    return df
