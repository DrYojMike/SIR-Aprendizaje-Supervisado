"""Entrena y evalúa un árbol de decisión."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from .preprocesamiento import VARIABLES, OBJETIVO, cargar_datos

ROOT = Path(__file__).resolve().parents[1]
RUTA_DATOS = ROOT / "data" / "raw" / "estaciones_congestion.csv"
RUTA_RESULTADOS = ROOT / "results"


def entrenar_y_evaluar(df, random_state=42):
    X, y = df[VARIABLES], df[OBJETIVO]
    if y.nunique() < 2:
        raise ValueError("El objetivo debe contener al menos dos clases.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y)
    modelo = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_split=4,
        min_samples_leaf=2, random_state=random_state)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    metricas = {
        "registros_totales": int(len(df)),
        "registros_entrenamiento": int(len(X_train)),
        "registros_prueba": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "clases": sorted(y.unique().tolist()),
        "origen_datos": sorted(df["origen_dato"].unique().tolist())
    }
    reporte = classification_report(y_test, pred, zero_division=0)
    matriz = confusion_matrix(y_test, pred, labels=modelo.classes_)
    return modelo, metricas, reporte, matriz


def guardar_resultados(modelo, metricas, reporte, matriz):
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    (RUTA_RESULTADOS / "metricas.json").write_text(
        json.dumps(metricas, indent=4, ensure_ascii=False), encoding="utf-8")
    (RUTA_RESULTADOS / "reporte_clasificacion.txt").write_text(
        reporte, encoding="utf-8")
    (RUTA_RESULTADOS / "reglas_arbol.txt").write_text(
        export_text(modelo, feature_names=VARIABLES), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(confusion_matrix=matriz,
        display_labels=modelo.classes_).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión – SIR")
    fig.tight_layout()
    fig.savefig(RUTA_RESULTADOS / "matriz_confusion.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(17, 9))
    plot_tree(modelo, feature_names=VARIABLES, class_names=modelo.classes_,
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title("Árbol de decisión – nivel de congestión")
    fig.tight_layout()
    fig.savefig(RUTA_RESULTADOS / "arbol_decision.png", dpi=150)
    plt.close(fig)


def ejecutar():
    df = cargar_datos(RUTA_DATOS)
    modelo, metricas, reporte, matriz = entrenar_y_evaluar(df)
    guardar_resultados(modelo, metricas, reporte, matriz)
    print("\\n=== RESULTADOS DEL MODELO SIR SUPERVISADO ===")
    print(f"Registros: {metricas['registros_totales']}")
    print(f"Entrenamiento: {metricas['registros_entrenamiento']}")
    print(f"Prueba: {metricas['registros_prueba']}")
    print(f"Accuracy: {metricas['accuracy']:.4f}")
    print(f"F1 macro: {metricas['f1_macro']:.4f}")
    print(reporte)
    print(f"Resultados guardados en {RUTA_RESULTADOS}")
    print("ADVERTENCIA: evaluación con datos sintéticos.")


if __name__ == "__main__":
    ejecutar()
