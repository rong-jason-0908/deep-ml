import numpy as np

def calculate_eigenvalues(a):
    e = np.linalg.eigvals(a)
    return e.tolist()