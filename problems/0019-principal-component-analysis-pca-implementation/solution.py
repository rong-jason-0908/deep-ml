import numpy as np

def pca(data, k):
    
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """

    # Your code here
    data = np.array(data, dtype=float)
    std = np.std(data, axis = 0, dtype=float)
    mean = np.mean(data, axis = 0, dtype=float)
    data -= mean
    data /= std
    covariance = np.cov(data, rowvar = False)
    _, vecs = np.linalg.eigh(covariance)
    for i in range(np.shape(vecs)[1]):
        if(vecs[0,i] < 0):
            vecs[:,i] *= -1
    vecs = vecs[:,np.shape(vecs)[1]:np.shape(vecs)[1]-k-1:-1]
    return vecs

