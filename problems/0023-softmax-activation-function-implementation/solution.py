import math
import numpy as np
def softmax(scores):
    scores = np.array(scores)
    max = np.max(scores, axis = -1, keepdims = True)
    scores -= max
    scores = np.exp(scores)
    sum = np.sum(scores, axis = -1)
    scores /= sum
    # Your code here
    #scores are passed in as (example, class)
    return scores


#1) argmax for each scores
#2) subtract max from each logit to get x-m
#3) exponentiate
#4) calculate sum
#5) divide each by sum to find probabilities
#6) return