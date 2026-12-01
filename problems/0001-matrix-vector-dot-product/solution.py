import numpy as np
def matrix_dot_vector(a,b):
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    a = np.array(a)
    b = np.array(b)
    if(a.shape[1] == b.shape[0]):
        return (a@b).tolist()
    else:
        return -1

