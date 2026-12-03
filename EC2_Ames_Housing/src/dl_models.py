"""Modelos de Deep Learning de la Parte II (PyTorch, CPU).

- MLPTasador: red densa (MLP) para regresión de log1p(SalePrice).
- AutoencoderTabular: comprime las variables estructurales de una casa en un vector (embedding).
- entrenar_red(): bucle de entrenamiento con early stopping usando el conjunto de validación.

Lo dejamos en un archivo aparte para que el notebook y la API usen exactamente las mismas clases.
"""
import copy
import random
import time

import numpy as np
import torch
from torch import nn


def fijar_semilla(seed=42):
    """Fija todas las semillas para que los resultados se puedan repetir."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class MLPTasador(nn.Module):
    """MLP: entrada (242 columnas) -> capas ocultas (Linear + BatchNorm + ReLU + Dropout) -> 1 salida."""

    def __init__(self, n_entrada, capas=(256, 128), dropout=0.2):
        super().__init__()
        bloques, n_prev = [], n_entrada
        for n in capas:
            bloques += [nn.Linear(n_prev, n), nn.BatchNorm1d(n), nn.ReLU(), nn.Dropout(dropout)]
            n_prev = n
        bloques.append(nn.Linear(n_prev, 1))
        self.red = nn.Sequential(*bloques)

    def forward(self, x):
        return self.red(x).squeeze(-1)


class AutoencoderTabular(nn.Module):
    """Encoder (n -> 32 -> 16 -> d) y decoder simétrico. El vector de tamaño d es el embedding de la casa."""

    def __init__(self, n_entrada, dim_latente=8, ocultas=(32, 16)):
        super().__init__()
        enc, n_prev = [], n_entrada
        for n in ocultas:
            enc += [nn.Linear(n_prev, n), nn.ReLU()]
            n_prev = n
        enc.append(nn.Linear(n_prev, dim_latente))
        dec, n_prev = [], dim_latente
        for n in reversed(ocultas):
            dec += [nn.Linear(n_prev, n), nn.ReLU()]
            n_prev = n
        dec.append(nn.Linear(n_prev, n_entrada))
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def codificar(self, x):
        self.eval()
        return self.encoder(torch.as_tensor(np.asarray(x), dtype=torch.float32)).numpy()


def entrenar_red(modelo, X_tr, y_tr, X_va, y_va, lr=1e-3, weight_decay=1e-4, epocas=400,
                 batch_size=64, paciencia=30, seed=42):
    """Entrena con Adam + MSE. Guarda los pesos de la mejor época en validación (early stopping).

    Para el autoencoder se pasa y = X (la red aprende a reconstruir su propia entrada).
    Devuelve el modelo con los mejores pesos y un historial con la pérdida de cada época.
    """
    fijar_semilla(seed)
    Xtr = torch.as_tensor(np.asarray(X_tr), dtype=torch.float32)
    ytr = torch.as_tensor(np.asarray(y_tr), dtype=torch.float32)
    Xva = torch.as_tensor(np.asarray(X_va), dtype=torch.float32)
    yva = torch.as_tensor(np.asarray(y_va), dtype=torch.float32)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    perdida = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)

    hist = {"train": [], "val": []}
    mejor, mejor_estado, sin_mejora = np.inf, None, 0
    t0 = time.time()
    for ep in range(epocas):
        modelo.train()
        orden = torch.randperm(len(Xtr), generator=gen)
        suma = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = orden[i:i + batch_size]
            if len(idx) < 2:          # BatchNorm necesita al menos 2 filas
                continue
            opt.zero_grad()
            loss = perdida(modelo(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            suma += loss.item() * len(idx)
        modelo.eval()
        with torch.no_grad():
            l_val = perdida(modelo(Xva), yva).item()
        hist["train"].append(suma / len(Xtr))
        hist["val"].append(l_val)
        if l_val < mejor - 1e-6:
            mejor, mejor_estado, sin_mejora = l_val, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    modelo.eval()
    hist["mejor_epoca"] = int(np.argmin(hist["val"])) + 1
    hist["tiempo_s"] = time.time() - t0
    return modelo, hist


def entrenar_ae_supervisado(ae, X_tr, y_tr, X_va, y_va, lam=2.0, lr=1e-3, weight_decay=1e-5, epocas=400,
                            batch_size=64, paciencia=40, seed=42):
    """Autoencoder multitarea: pérdida = reconstrucción + lam * error al predecir el log-precio desde el embedding.

    El precio solo se usa para ENTRENAR (casas de train). Para codificar una casa nueva el encoder
    solo necesita sus 14 variables físicas, así que no hay fuga de información.
    """
    fijar_semilla(seed)
    cabeza = nn.Linear(ae.encoder[-1].out_features, 1)
    Xtr, ytr = torch.as_tensor(np.asarray(X_tr), dtype=torch.float32), torch.as_tensor(np.asarray(y_tr), dtype=torch.float32)
    Xva, yva = torch.as_tensor(np.asarray(X_va), dtype=torch.float32), torch.as_tensor(np.asarray(y_va), dtype=torch.float32)
    opt = torch.optim.Adam(list(ae.parameters()) + list(cabeza.parameters()), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    def perdida(X, y):
        z = ae.encoder(X)
        return ((ae.decoder(z) - X) ** 2).mean() + lam * ((cabeza(z).squeeze(-1) - y) ** 2).mean()

    hist = {"train": [], "val": []}
    mejor, mejor_estado, sin_mejora = np.inf, None, 0
    for ep in range(epocas):
        ae.train()
        orden = torch.randperm(len(Xtr), generator=gen)
        suma = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = orden[i:i + batch_size]
            opt.zero_grad()
            loss = perdida(Xtr[idx], ytr[idx])
            loss.backward()
            opt.step()
            suma += loss.item() * len(idx)
        with torch.no_grad():
            l_val = perdida(Xva, yva).item()
        hist["train"].append(suma / len(Xtr))
        hist["val"].append(l_val)
        if l_val < mejor - 1e-6:
            mejor, mejor_estado, sin_mejora = l_val, copy.deepcopy(ae.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    ae.load_state_dict(mejor_estado)
    ae.eval()
    hist["mejor_epoca"] = int(np.argmin(hist["val"])) + 1
    return ae, hist


@torch.no_grad()
def predecir(modelo, X):
    modelo.eval()
    return modelo(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()
