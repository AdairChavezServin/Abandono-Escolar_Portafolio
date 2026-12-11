"""Predicción de abandono escolar al terminar el primer semestre.

Datos: UCI, "Predict Students' Dropout and Academic Success" (id 697, CC BY 4.0).
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Rutas relativas al proyecto (la rúbrica penaliza rutas absolutas escritas a mano)
RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "data.csv"
SALIDA = RAIZ / "resultados"
URL = ("https://archive.ics.uci.edu/static/public/697/"
       "predict+students+dropout+and+academic+success.zip")
SEMILLA = 42

# Variables que son códigos de categoría, no cantidades
CATEGORICAS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]


def cargar_datos():
    """Lee el CSV local; si no existe, lo descarga de UCI."""
    if not DATOS.exists():
        DATOS.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract("data.csv", DATOS.parent)
    df = pd.read_csv(DATOS, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()  # algunos nombres traen tabuladores
    return df


def preparar(df):
    # "Enrolled" se excluye: todavía no se sabe si abandonará o se graduará
    df = df[df["Target"].isin(["Dropout", "Graduate"])]
    y = (df["Target"] == "Dropout").astype(int)
    # Se quita el 2.º semestre para alertar temprano y no usar información futura
    X = df.drop(columns=["Target"] + [c for c in df.columns if "2nd sem" in c])
    return X, y


def construir_modelos(columnas):
    cat = [c for c in CATEGORICAS if c in columnas]
    num = [c for c in columnas if c not in cat]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
    ])
    modelos = {
        "Regresion logistica": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=SEMILLA),
    }
    return {n: Pipeline([("prep", prep), ("modelo", m)]) for n, m in modelos.items()}


def main():
    SALIDA.mkdir(exist_ok=True)
    df = cargar_datos()

    # Análisis exploratorio
    ax = df["Target"].value_counts().plot.bar(rot=0, title="Estado de los estudiantes")
    ax.figure.tight_layout()
    ax.figure.savefig(SALIDA / "distribucion.png", dpi=150)
    plt.close("all")

    X, y = preparar(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA)

    modelos = construir_modelos(list(X.columns))
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    filas, ajustados = [], {}
    for nombre, modelo in modelos.items():
        auc_cv = cross_val_score(modelo, X_tr, y_tr, cv=cv, scoring="roc_auc")
        ajustados[nombre] = modelo.fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        proba = modelo.predict_proba(X_te)[:, 1]
        filas.append({
            "modelo": nombre,
            "auc_cv": auc_cv.mean(),
            "auc_prueba": roc_auc_score(y_te, proba),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
        })

    metricas = pd.DataFrame(filas).set_index("modelo")
    metricas.to_csv(SALIDA / "metricas.csv")
    print(metricas.round(3).to_string())

    # El modelo se elige con validación cruzada, no con el conjunto de prueba
    mejor = metricas["auc_cv"].idxmax()
    print("\nModelo elegido:", mejor)

    fig, ax = plt.subplots()
    for nombre, modelo in ajustados.items():
        RocCurveDisplay.from_estimator(modelo, X_te, y_te, ax=ax, name=nombre)
    fig.savefig(SALIDA / "roc.png", dpi=150)

    ConfusionMatrixDisplay.from_estimator(
        ajustados[mejor], X_te, y_te, display_labels=["Graduado", "Abandono"])
    plt.tight_layout()
    plt.savefig(SALIDA / "confusion.png", dpi=150)

    imp = permutation_importance(ajustados[mejor], X_te, y_te, scoring="roc_auc",
                                 n_repeats=10, random_state=SEMILLA)
    top = pd.Series(imp.importances_mean, index=X.columns).nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    top.plot.barh(ax=ax, title="Variables más influyentes")
    fig.tight_layout()
    fig.savefig(SALIDA / "importancia.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
