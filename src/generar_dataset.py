"""Genera datos sintéticos etiquetados para clasificación supervisada."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUTA_SALIDA = ROOT / "data" / "raw" / "estaciones_congestion.csv"


def generar_dataset(cantidad=300, random_state=42):
    if cantidad < 30:
        raise ValueError("Se requieren al menos 30 observaciones.")
    rng = np.random.default_rng(random_state)
    registros = []
    for i in range(cantidad):
        pasajeros_dia = int(np.clip(rng.normal(18000, 12500), 500, 65000))
        pasajeros_hora_pico = int(np.clip(
            pasajeros_dia * rng.uniform(0.07, 0.16), 50, 9000))
        conexiones = int(np.clip(rng.normal(4, 2), 1, 12))
        tiempo_espera_min = round(float(np.clip(rng.normal(6, 2.5), 1, 18)), 2)

        # Etiqueta creada con una regla artificial; no es una medición real.
        indice = (0.48 * pasajeros_dia / 65000
                  + 0.27 * pasajeros_hora_pico / 9000
                  + 0.15 * tiempo_espera_min / 18
                  + 0.10 * conexiones / 12
                  + rng.normal(0, 0.035))
        nivel = "BAJA" if indice < 0.22 else "MEDIA" if indice < 0.43 else "ALTA"
        registros.append({
            "estacion": f"Estacion_{(i % 60) + 1:03d}",
            "pasajeros_dia": pasajeros_dia,
            "pasajeros_hora_pico": pasajeros_hora_pico,
            "conexiones": conexiones,
            "tiempo_espera_min": tiempo_espera_min,
            "nivel_congestion": nivel,
            "origen_dato": "SIMULADO"
        })
    df = pd.DataFrame(registros)
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_SALIDA, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    df = generar_dataset()
    print(f"Dataset generado: {RUTA_SALIDA}")
    print(f"Registros: {len(df)}")
    print(df["nivel_congestion"].value_counts())
    print("ADVERTENCIA: todos los registros son sintéticos.")
