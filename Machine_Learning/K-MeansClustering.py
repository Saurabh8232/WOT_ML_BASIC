#K-means clustering example
from sklearn.cluster import KMeans

a = [
    [10],
    [20],
    [30],
    [40],
    [50],
    [60],
    [70],
    [80],
]


model = KMeans(n_clusters=2)
model.fit(a)
print(model.labels_)

# K-means clustering on unlabeled data 

from sklearn.cluster import KMeans
X=[[30],[40],[50],[70]]
model=KMeans(n_clusters=2,random_state=42)
model.fit(X)
print(model.labels_)


# K-means clustering on unlabeled data using pandas

import pandas as pd
from sklearn.cluster import KMeans

data = pd.read_csv('data.csv')
X = data
model = KMeans(n_clusters=3, random_state=42)
model.fit(X)
labels = model.labels_

# Get the centroids of the clusters
centroids = model.cluster_centers_

# Print the results
print(data.columns)
print("Cluster Labels:", labels)
print("Centroids:", centroids)
