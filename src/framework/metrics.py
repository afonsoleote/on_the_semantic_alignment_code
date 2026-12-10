import numpy as np

def causal_effect(y_hat, y_hat_i):
    diff = y_hat - y_hat_i
    return round(diff.mean(), 4)

def causal_effect_abs(y_hat, y_hat_i):
    return round(np.abs(y_hat - y_hat_i).mean(), 4)