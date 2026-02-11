import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from kneed import KneeLocator

X,y=make_blobs(n_samples=1000,centers=3,n_features=2)
# print(X)

plt.scatter(X[:,0],X[:,1],c=y)
# plt.show()


#  Standarization of data 
scaler=StandardScaler()

# Split the train test data 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42)

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

## Elbow method To select K Value
wcss=[]
for k in range(1,11):
    kmeans=KMeans(n_clusters=k,init="k-means++")
    kmeans.fit(X_train_scaled)
    wcss.append(kmeans.inertia_)

# print(wcss)

## plot elbow curve
# plt.plot(range(1,11),wcss)
# plt.xticks(range(1,11))
# plt.xlabel("Number of Clustrers")
# plt.ylabel("WCSS")
# plt.show()


# kmeans=KMeans(n_clusters=3,init="k-means++")
# kmeans.fit_predict(X_train_scaled)
# y_pred=kmeans.predict(X_test_scaled)
# plt.scatter(X_test[:,0],X_test[:,1],c=y_pred)
# plt.show()


## Validating the k value
## kneelocator
## Silhoutee scoring
## kneelocator
# !pip install kneed


kl=KneeLocator(range(1,11),wcss,curve="convex",direction="decreasing")
kl.elbow

## silhoutte score
from sklearn.metrics import silhouette_score
silhouette_coefficients=[]
for k in range(2,11):
    kmeans=KMeans(n_clusters=k,init="k-means++")
    kmeans.fit(X_train_scaled)
    score=silhouette_score(X_train_scaled,kmeans.labels_)
    silhouette_coefficients.append(score)
print(silhouette_coefficients)

## plotting silhouette score
plt.plot(range(2,11),silhouette_coefficients)
plt.xticks(range(2,11))
plt.xlabel("Number of Cluters")
plt.ylabel("Silhoutte Coeffecient")
plt.show()
