import numpy as np


def calc_business_cost(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> float:
    """Exemplo de regra de negócio: falso negativo custa 100, falso positivo custa 10."""
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    return float(fn * 100 + fp * 10)