import numpy as np

def linear_regression_gradient_descent(x, y, alpha, iter):
    """
    Perform linear regression using gradient descent.

    Args:
        X: Feature matrix of shape (m, n) where first column is all ones (for intercept)
        y: Target vector of shape (m,)
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D array of shape (n,)
    """
    x = np.array(x)
    y = np.array(y)
    m, n = x.shape
    y = y.reshape(-1, 1)  # Ensure y is a column vector, shape 1xn
    theta = np.zeros((n, 1))  # Initialize weights to zeros

    for i in range(iter):
        pred = x@theta
        e = (pred-y)
        gradient = (x.T@e)/m
        theta-=gradient*alpha
    return theta.flatten()