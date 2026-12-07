"""Variables derivadas por bloque (transformador del Pipeline).

Es la misma clase del cuaderno de la Etapa 2, movida a un modulo para que el
modelo guardado con joblib se pueda cargar fuera del cuaderno.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class EventFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, add_totals=False, add_proportions=False):
        self.add_totals = add_totals
        self.add_proportions = add_proportions

    def fit(self, X, y=None):
        self.input_names_ = list(X.columns)
        return self

    def transform(self, X):
        A = np.asarray(X, dtype=float)
        partes = [A]
        total = A.sum(axis=1, keepdims=True)
        if self.add_totals:
            partes += [total, (A > 0).sum(axis=1, keepdims=True)]
        if self.add_proportions:
            partes.append(A / np.maximum(total, 1))
        return np.hstack(partes)

    def get_feature_names_out(self, input_features=None):
        nombres = list(input_features) if input_features is not None else self.input_names_
        salida = list(nombres)
        if self.add_totals:
            salida += ["total_eventos", "tipos_distintos"]
        if self.add_proportions:
            salida += [f"prop_{n}" for n in nombres]
        return np.array(salida, dtype=object)
