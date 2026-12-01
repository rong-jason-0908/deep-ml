import numpy as np

def matrixmul(a,b):
    a = np.array(a)
    b = np.array(b)
    if(a.shape[1] == b.shape[0]):
        return a@b.tolist()

    return -1