"""Monitoreo del modelo en producción: PSI (drift de datos) y error cuando llegan precios reales."""
import numpy as np


def psi(referencia, actual, bins=10):
    """Population Stability Index entre la distribución de referencia (train) y la actual.

    Regla usada en la industria: PSI < 0.10 estable · 0.10–0.25 cambio moderado · > 0.25 cambio fuerte.
    Los cortes se calculan con los cuantiles de la referencia.
    """
    referencia = np.asarray(referencia, dtype=float)
    actual = np.asarray(actual, dtype=float)
    cortes = np.unique(np.quantile(referencia, np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    p_ref = np.histogram(referencia, cortes)[0] / len(referencia)
    p_act = np.histogram(actual, cortes)[0] / max(len(actual), 1)
    p_ref, p_act = np.clip(p_ref, 1e-4, None), np.clip(p_act, 1e-4, None)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def estado_psi(valor):
    if valor < 0.10:
        return "estable"
    if valor < 0.25:
        return "vigilar"
    return "alerta"
