import math
import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-1*x))

def MSE(yhat, y):
    abc = 2*np.ones_like(yhat)
    return np.round((np.sum(np.power((y-yhat),abc)))/np.shape(yhat)[0],4)

def single_neuron_model(features, labels, weights, bias):
    # Your code here
    features = np.array(features)
    labels = np.array(labels)
    weights = np.array(weights)
    bias = np.array(bias)
    out = features
    weights = weights.T
    out = features @ weights
    out += bias
    out = sigmoid(out)
    out = np.round(out,4) 
    mse = MSE(out, labels.T)
    return out.tolist(), mse



