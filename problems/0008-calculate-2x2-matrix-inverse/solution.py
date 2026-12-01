import numpy as np

def inverse_2x2(a):
    a = np.array(a)
    if(np.linalg.det(a) == 0):
        return 'None'
    else:
        return (np.linalg.inv(a)).tolist()