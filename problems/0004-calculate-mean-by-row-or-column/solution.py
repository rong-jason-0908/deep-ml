import numpy as np

def calculate_matrix_mean(a,mode):
    a = np.array(a)
    if(mode == 'row'):
        ans = np.mean(a,axis = 1)
    else:
        ans = np.mean(a,axis = 0)
    return ans.tolist()