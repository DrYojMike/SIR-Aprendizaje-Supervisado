import pandas as pd
import pytest
from src.generar_dataset import generar_dataset
from src.modelo_supervisado import entrenar_y_evaluar
from src.preprocesamiento import cargar_datos


def test_generador_crea_datos_etiquetados():
    df = generar_dataset(90, 10)
    assert len(df) == 90
    assert set(df.nivel_congestion).issubset({"BAJA", "MEDIA", "ALTA"})
    assert set(df.origen_dato) == {"SIMULADO"}


def test_generador_es_reproducible():
    pd.testing.assert_frame_equal(generar_dataset(60, 21),
                                  generar_dataset(60, 21))


def test_archivo_inexistente():
    with pytest.raises(FileNotFoundError):
        cargar_datos("no_existe.csv")


def test_columnas_faltantes(tmp_path):
    ruta = tmp_path / "incompleto.csv"
    pd.DataFrame({"estacion": ["A"]}).to_csv(ruta, index=False)
    with pytest.raises(ValueError):
        cargar_datos(ruta)


def test_entrenamiento_y_metricas():
    df = generar_dataset(120, 42)
    modelo, metricas, reporte, matriz = entrenar_y_evaluar(df)
    assert modelo is not None
    assert metricas["registros_entrenamiento"] == 90
    assert metricas["registros_prueba"] == 30
    assert 0 <= metricas["accuracy"] <= 1
    assert matriz.shape == (len(modelo.classes_), len(modelo.classes_))
    assert "precision" in reporte


def test_rechaza_una_sola_clase():
    df = generar_dataset(60, 42)
    df["nivel_congestion"] = "BAJA"
    with pytest.raises(ValueError):
        entrenar_y_evaluar(df)
