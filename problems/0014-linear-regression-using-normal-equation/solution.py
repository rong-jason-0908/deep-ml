import numpy as np
def linear_regression_normal_equation(x,y):
    x = np.array(x)
    y = np.array(y)
    return np.linalg.inv(x.T@x)@x.T@y 
