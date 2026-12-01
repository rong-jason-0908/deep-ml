import numpy as np

def calculate_covariance_matrix(a):
    a = np.array(a)
    return np.cov(a).tolist()