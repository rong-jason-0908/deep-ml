import numpy as np
def k_means_clustering(points, k, centroids, iter):
    # Your code here
    points = np.array(points)
    centroids = np.array(centroids, dtype = float)
    assign = np.zeros((len(points),))
    for i in range(iter):
        for j in range(len(points)):
            dist = np.linalg.norm(points[j] - centroids, axis = 1)
            local = np.argmin(dist)
            assign[j] = local
        for m in range(len(centroids)):
            cluster = points[assign == m]
            if(len(cluster) > 0):
                centroids[m] = np.mean(cluster, axis = 0)
    centroids = np.array(centroids)
    return centroids