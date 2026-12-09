import numpy as np
import math
def sigmoid(x):
    return 1/(1+np.exp(-1*x))

def MSE(yhat, y):
    abc = 2*np.ones_like(yhat)
    return (np.sum(np.power((y-yhat),abc)))/np.shape(yhat)[0]

def forward(features, labels, weights, bias):
    # Your code here
    features = np.array(features)
    labels = np.array(labels)
    weights = np.array(weights)
    bias = np.array(bias)
    out = features
    weights = weights.T
    out = features @ weights
    out += bias
    mse = MSE(sigmoid(out), labels.T)
    return out, mse

def train_neuron(features, labels, initw, initb, lr, epochs):
    features = np.array(features)
    labels = np.array(labels)
    weights = np.array(initw)
    bias = np.array(initb)
    losses = []
    for i in range(epochs):
        out, mse= forward(features, labels, weights, bias)
        a = sigmoid(out)
        losses.append(mse)
        dsig = a*(np.ones_like(out)-a)
        oneovern = 1/(features.shape[0])
        wgradient = oneovern*2*(a-labels)*dsig@features
        bgradient = oneovern*2*(a-labels)*dsig
        weights = np.astype(weights, np.float64)
        weights -= np.ones_like(weights)*wgradient*lr
        bias = np.astype(bias, np.float64)
        bias -= np.sum(bgradient, axis = -1)*lr
    return np.round(weights,4), np.round(bias,4), np.round(losses,4)
