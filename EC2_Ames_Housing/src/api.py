"""API de inferencia (fase 6 CRISP-DM: Despliegue).

Ejecutar desde la raíz del repositorio:
    uvicorn src.api:app --port 8000
Luego abrir:
    http://127.0.0.1:8000/        -> demo (formulario sencillo)
    http://127.0.0.1:8000/docs    -> documentación automática (Swagger) para probar los endpoints

Endpoints: GET /health · POST /tasar · POST /similares
Cada tasación se guarda en logs/predicciones.csv para el monitoreo (ver src/monitoring.py).
"""
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.sistema import RAIZ, TasadorAmes

app = FastAPI(title="Tasador Ames — Parte II", version="2.0",
              description="Tasación de viviendas + propiedades similares (SIS-351 Machine Learning)")
tasador = TasadorAmes()
LOG = RAIZ / "logs" / "predicciones.csv"


class Casa(BaseModel):
    """Datos de la vivienda. Lo que no se envía se completa con el valor típico de Ames."""
    barrio: str = Field("NAmes", description="Código del barrio (Neighborhood), p. ej. CollgCr, NridgHt, OldTown")
    area_habitable: float = Field(..., gt=300, le=4000, description="Gr Liv Area en ft² (modelo válido hasta 4000)")
    calidad_general: int = Field(..., ge=1, le=10, description="Overall Qual 1–10")
    anio_construccion: int = Field(..., ge=1870, le=2011)
    condicion_general: int = Field(5, ge=1, le=10)
    anio_remodelacion: Optional[int] = Field(None, ge=1950, le=2011)
    area_sotano: float = Field(0, ge=0, le=4000)
    area_segundo_piso: Optional[float] = Field(None, ge=0, le=2500)
    garaje_autos: int = Field(2, ge=0, le=4)
    banos_completos: int = Field(2, ge=0, le=4)
    medios_banos: int = Field(0, ge=0, le=2)
    dormitorios: int = Field(3, ge=0, le=8)
    calidad_cocina: str = Field("TA", pattern="^(Po|Fa|TA|Gd|Ex)$")
    calidad_exterior: str = Field("TA", pattern="^(Po|Fa|TA|Gd|Ex)$")
    chimeneas: int = Field(0, ge=0, le=4)
    area_lote: float = Field(9500, gt=1000, le=250000)
    anio_venta: int = Field(2010, ge=2006, le=2030)
    aire_central: str = Field("Y", pattern="^(Y|N)$")


def _guardar_log(datos, res, ms):
    LOG.parent.mkdir(exist_ok=True)
    nuevo = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "version", "latencia_ms", "precio_estimado"] + list(datos.keys()))
        w.writerow([datetime.now().isoformat(timespec="seconds"), res["version"], round(ms, 1),
                    round(res["precio_estimado"])] + list(datos.values()))


@app.get("/health")
def health():
    return {"estado": "ok", "modelo": tasador.config["nombre"], "version": tasador.config["version"],
            "casas_en_indice": len(tasador.referencia)}


@app.post("/tasar")
def tasar(casa: Casa):
    t0 = time.perf_counter()
    datos = casa.model_dump(exclude_none=True)
    res = tasador.tasar(tasador.construir_casa(datos))[0]
    ms = (time.perf_counter() - t0) * 1000
    _guardar_log(datos, res, ms)
    return {**res, "latencia_ms": round(ms, 1)}


@app.post("/similares")
def similares(casa: Casa, k: int = 5):
    X = tasador.construir_casa(casa.model_dump(exclude_none=True))
    tabla = tasador.similares(X, k=min(max(k, 1), 20))[0]
    return {"k": len(tabla), "precio_mediano_comparables": float(tabla["SalePrice"].median()),
            "comparables": tabla.to_dict(orient="records")}


DEMO_HTML = (Path(__file__).parent / "demo.html")


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML.read_text(encoding="utf-8")
