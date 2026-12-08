import math

def sigmoid(z):
    result = 1/(1+math.e**(-1*z))
    #Your code here
    return result