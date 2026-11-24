"""Pruebas del MLP (src/models/mlp.py) con datos sintéticos: no necesitan imágenes."""

import joblib
import numpy as np

from src.models.mlp import MLPClasificador


def _datos(n=600, d=10, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)               # desbalance 65/35
    X = rng.normal(size=(n, d)) * np.array([1.0] * (d - 1) + [500.0])   # una característica con escala enorme
    X[:, 0] += 3.0 * y                                   # señal en la primera característica
    return X, np.where(y == 1, "mala", "buena")


def test_aprende_y_devuelve_probabilidades():
    X, y = _datos()
    m = MLPClasificador(ocultas=(16,), epocas=40, paciencia=8).fit(X[:450], y[:450], X[450:], y[450:])
    prob = m.predict_proba(X[450:])
    assert prob.shape == (150, 2)
    assert np.allclose(prob.sum(1), 1.0, atol=1e-5)
    assert (m.predict(X[450:]) == y[450:]).mean() > 0.8
    assert list(m.classes_) == ["buena", "mala"]


def test_se_puede_guardar_y_cargar(tmp_path):
    X, y = _datos()
    m = MLPClasificador(ocultas=(8,), epocas=5).fit(X, y)            # sin validación: separa el 10 %
    joblib.dump(m, tmp_path / "mlp.joblib")
    m2 = joblib.load(tmp_path / "mlp.joblib")
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X), atol=1e-6)


def test_funciona_con_tres_clases():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300)
    X = rng.normal(size=(300, 5)) + y[:, None]
    m = MLPClasificador(ocultas=(8,), epocas=30).fit(X, np.array(["buena", "mala", "regular"])[y])
    assert m.predict_proba(X).shape == (300, 3)
