import numpy as np

def reshape_matrix(a, new_shape):
    a = np.array(a)
    if(a.shape[0]*a.shape[1] == new_shape[0]*new_shape[1]):
        reshaped_matrix = np.reshape(a,new_shape)
        return reshaped_matrix.tolist()
    else:
        return []