import numpy as np

def transform_matrix(a, t, s):
    a = np.array(a)
    t = np.array(t)
    s = np.array(s)
    if(np.linalg.det(t) == 0 or np.linalg.det(s) == 0):
        return -1
    else:
        return (np.linalg.inv(t)@a@s).tolist()