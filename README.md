# SIR – Aprendizaje supervisado con árboles de decisión

## Objetivo
Ampliar el Sistema Inteligente de Rutas (SIR) mediante un clasificador que estime el nivel de congestión de una estación: `BAJA`, `MEDIA` o `ALTA`.

> **Advertencia:** el dataset incluido es sintético, creado para practicar. No contiene mediciones oficiales de TransMilenio ni debe usarse para decisiones operativas reales.

## Estructura
```text
data/raw/                  Dataset generado
data/processed/            Datos preparados
results/                   Métricas, reglas y gráficos generados
src/generar_dataset.py     Generación de datos etiquetados
src/preprocesamiento.py   Validación de datos
src/modelo_supervisado.py Árbol de decisión y evaluación
tests/test_modelo.py      Pruebas automatizadas
```

## Instalación
Ubuntu/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Windows PowerShell:
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Ejecución
Desde la raíz del proyecto:
```bash
python -m src.generar_dataset
python -m src.modelo_supervisado
python -m pytest -v
```

## Resultados
Se generan `results/metricas.json`, `reporte_clasificacion.txt`, `reglas_arbol.txt`, `matriz_confusion.png` y `arbol_decision.png`.

## Interpretación
El modelo aprende patrones creados artificialmente. Una métrica alta no demuestra que clasifique correctamente la congestión real. Para un uso real se necesitan datos históricos autorizados, etiquetas verificadas y validación adicional.

## Git
Cada integrante debe realizar aportes propios y commits descriptivos. No fabriquen commits ni atribuyan trabajo ajeno.
```bash
git init
git add .
git commit -m "Create supervised learning project structure"
git branch -M main
git remote add origin URL_DEL_REPOSITORIO
git push -u origin main
```
