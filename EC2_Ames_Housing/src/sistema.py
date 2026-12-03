"""Sistema integrado de tasación (Parte II): carga los artefactos guardados por el notebook PII
y ofrece dos funciones principales:

    tasador = TasadorAmes()                 # lee models/pii/
    tasador.tasar(casa)       -> precio estimado + intervalo 80 % + segmento de mercado
    tasador.similares(casa)   -> k propiedades similares (búsqueda en el espacio del autoencoder)

La misma clase la usan el notebook (demo), la API FastAPI (src/api.py) y los tests (tests/).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.dl_models import AutoencoderTabular, MLPTasador
from src.features import AmesFeatures, UNSUP_COLS

RAIZ = Path(__file__).resolve().parents[1]
DIR_MODELOS = RAIZ / "models" / "pii"

# Nombres "amigables" que acepta la API -> columna original del dataset
CAMPOS_API = {
    "barrio": "Neighborhood",
    "area_habitable": "Gr Liv Area",
    "calidad_general": "Overall Qual",
    "condicion_general": "Overall Cond",
    "anio_construccion": "Year Built",
    "anio_remodelacion": "Year Remod/Add",
    "area_sotano": "Total Bsmt SF",
    "area_primer_piso": "1st Flr SF",
    "area_segundo_piso": "2nd Flr SF",
    "garaje_autos": "Garage Cars",
    "banos_completos": "Full Bath",
    "medios_banos": "Half Bath",
    "dormitorios": "Bedroom AbvGr",
    "calidad_cocina": "Kitchen Qual",
    "calidad_exterior": "Exter Qual",
    "chimeneas": "Fireplaces",
    "area_lote": "Lot Area",
    "anio_venta": "Yr Sold",
    "aire_central": "Central Air",
}


def features_estructurales(X):
    """Las 14 variables 'físicas' de la casa (sin precio ni barrio), igual que en la Parte I."""
    F = AmesFeatures().transform(X)[UNSUP_COLS].copy()
    F["Lot Area"] = np.log1p(F["Lot Area"])          # muy asimétrica: en log para que no domine la distancia
    return F


class TasadorAmes:
    def __init__(self, carpeta=DIR_MODELOS):
        c = Path(carpeta)
        self.config = json.loads((c / "modelo_final.json").read_text(encoding="utf-8"))
        self.preprocess = joblib.load(c / "preprocess.joblib")
        self.lasso = joblib.load(c / "lasso.joblib")
        cfg_mlp = self.config["mlp"]
        self.mlps = []                                   # ensamble de varias redes (una por semilla)
        for archivo in cfg_mlp["archivos"]:
            red = MLPTasador(cfg_mlp["n_entrada"], tuple(cfg_mlp["capas"]), cfg_mlp["dropout"])
            red.load_state_dict(torch.load(c / archivo, weights_only=True))
            red.eval()
            self.mlps.append(red)
        cfg_ae = self.config["autoencoder"]
        self.ae = AutoencoderTabular(cfg_ae["n_entrada"], cfg_ae["dim_latente"], tuple(cfg_ae["ocultas"]))
        self.ae.load_state_dict(torch.load(c / "autoencoder.pt", weights_only=True))
        self.ae.eval()
        self.espacio = self.config["espacio_comparables"]   # "autoencoder", "pca" o "estandarizado"
        extra = joblib.load(c / "indice_comparables.joblib")
        self.prep_estructural = extra["prep_estructural"]
        self.indice = extra["indice"]
        self.referencia = extra["referencia"]          # casas del índice con su precio real
        self.pca = extra.get("pca")
        self.kmeans = extra["kmeans"]
        self.nombres_segmento = extra["nombres_segmento"]
        self.plantilla = extra["plantilla"]            # casa "típica" de train para rellenar lo que falte

    # ---------- entrada ----------
    def construir_casa(self, datos):
        """dict con campos amigables (o columnas originales) -> DataFrame de 1 fila con todas las columnas."""
        fila = self.plantilla.copy()
        for k, v in datos.items():
            if v is None:
                continue
            col = CAMPOS_API.get(k, k)
            if col in fila.columns:
                fila[col] = v
        # coherencia mínima entre campos relacionados
        if "area_primer_piso" not in datos and "area_habitable" in datos:
            segundo = datos.get("area_segundo_piso") or 0
            fila["1st Flr SF"] = float(datos["area_habitable"]) - float(segundo)
            fila["2nd Flr SF"] = float(segundo)
        if "anio_remodelacion" not in datos and "anio_construccion" in datos:
            fila["Year Remod/Add"] = datos["anio_construccion"]
        if "garaje_autos" in datos:
            fila["Garage Area"] = 260.0 * float(datos["garaje_autos"])
        return fila

    # ---------- predicción ----------
    def _log_pred(self, X):
        Xt = self.preprocess.transform(X).astype(np.float32)
        p_lasso = np.log1p(self.lasso.predict(Xt))
        with torch.no_grad():
            z = np.mean([red(torch.as_tensor(Xt)).numpy() for red in self.mlps], axis=0)
        p_mlp = z * self.config["mlp"]["y_std"] + self.config["mlp"]["y_mean"]
        w = self.config["peso_mlp"]                      # 0 = solo Lasso, 1 = solo MLP
        return (1 - w) * p_lasso + w * p_mlp

    def tasar(self, X):
        lp = self._log_pred(X)
        q_lo, q_hi = self.config["intervalo_80_log"]
        seg = self.kmeans.predict(self.prep_estructural.transform(features_estructurales(X)).astype(np.float32))
        return [{
            "precio_estimado": float(np.expm1(v)),
            "intervalo_80": [float(np.expm1(v + q_lo)), float(np.expm1(v + q_hi))],
            "segmento": self.nombres_segmento[int(s)],
            "modelo": self.config["nombre"],
            "version": self.config["version"],
        } for v, s in zip(lp, seg)]

    # ---------- recuperación de propiedades similares ----------
    def embedding(self, X):
        S = self.prep_estructural.transform(features_estructurales(X)).astype(np.float32)
        if self.espacio == "autoencoder":
            return self.ae.codificar(S)
        if self.espacio == "pca":
            return self.pca.transform(S)
        return S

    def similares(self, X, k=5):
        dist, idx = self.indice.kneighbors(self.embedding(X), n_neighbors=k)
        salida = []
        for d_fila, i_fila in zip(dist, idx):
            tabla = self.referencia.iloc[i_fila].copy()
            tabla.insert(0, "distancia", np.round(d_fila, 3))
            salida.append(tabla)
        return salida
