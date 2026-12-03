"""Pruebas del sistema servido (Parte II). Ejecutar desde la raíz:  python -m pytest -q tests
Requiere haber ejecutado antes el notebook PII (crea models/pii/)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402
from src.api import Casa, app  # noqa: E402
from src.sistema import TasadorAmes  # noqa: E402

cliente = TestClient(app)
CASA = {"barrio": "CollgCr", "area_habitable": 1800, "calidad_general": 7, "anio_construccion": 2003,
        "area_sotano": 900, "area_segundo_piso": 800, "garaje_autos": 2}


def precio(**cambios):
    return cliente.post("/tasar", json={**CASA, **cambios}).json()["precio_estimado"]


# ---- 1. Servicio y reproducibilidad ----
def test_health():
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_misma_casa_mismo_precio():
    assert precio() == precio()


def test_carga_independiente_da_lo_mismo():
    t = TasadorAmes()                                   # mismos datos que recibe la API (con sus valores por defecto)
    datos = Casa(**CASA).model_dump(exclude_none=True)
    assert abs(t.tasar(t.construir_casa(datos))[0]["precio_estimado"] - precio()) < 1e-6


# ---- 2. Validez de la salida ----
def test_precio_positivo_y_razonable():
    assert 30_000 < precio() < 800_000


def test_intervalo_contiene_al_precio():
    r = cliente.post("/tasar", json=CASA).json()
    assert r["intervalo_80"][0] < r["precio_estimado"] < r["intervalo_80"][1]


# ---- 3. Validación y robustez de la entrada ----
@pytest.mark.parametrize("campo,valor", [("area_habitable", 9000), ("calidad_general", 11),
                                         ("anio_construccion", 1500), ("calidad_cocina", "XX")])
def test_rechaza_datos_imposibles(campo, valor):
    assert cliente.post("/tasar", json={**CASA, campo: valor}).status_code == 422


def test_solo_campos_obligatorios():
    r = cliente.post("/tasar", json={"area_habitable": 1500, "calidad_general": 6, "anio_construccion": 1975})
    assert r.status_code == 200


def test_barrio_desconocido_no_rompe():
    assert cliente.post("/tasar", json={**CASA, "barrio": "BarrioNuevo"}).status_code == 200


# ---- 4. Sentido económico (monotonía) ----
def test_mas_area_mas_precio():
    assert precio(area_habitable=2200, area_segundo_piso=1100) > precio()


def test_mas_calidad_mas_precio():
    assert precio(calidad_general=8) > precio()


def test_mas_antigua_menos_precio():
    assert precio(anio_construccion=1960, anio_remodelacion=1960) < precio()


# ---- 5. Propiedades similares ----
def test_similares_formato():
    r = cliente.post("/similares?k=5", json=CASA).json()
    assert r["k"] == 5
    dist = [c["distancia"] for c in r["comparables"]]
    assert dist == sorted(dist) and all(c["SalePrice"] > 0 for c in r["comparables"])


def test_similares_parecidos_en_calidad():
    r = cliente.post("/similares?k=5", json=CASA).json()
    assert np.mean([abs(c["Overall Qual"] - CASA["calidad_general"]) for c in r["comparables"]]) <= 1.5
