import numpy as np

def feature_scaling(a):
    # Your code here
    #output standardized and minmax
    a = np.array(a)
    #standardize first, for each value, (x-mean)/std 
    mean = np.mean(a, axis = 0)
    std = np.std(a, axis = 0)
    standardized_data  = (a-mean)/std

    #minmax normal
    min = a.min(axis = 0)
    max = a.max(axis = 0)

    normalized_data = (a-min)/(max-min)
    return standardized_data, normalized_data