import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import scipy.cluster.hierarchy as sc
from sklearn.cluster import AgglomerativeClustering

## Import IRIS dataset
iris=datasets.load_iris()
iris_data=pd.DataFrame(iris.data)
iris_data.columns=iris.feature_names
# print(iris_data)

## Standardization

scaler=StandardScaler()
X_scaled=scaler.fit_transform(iris_data)
# print(X_scaled)

## Apply the PCA
from sklearn.decomposition import PCA
pca=PCA(n_components=2)
pca_scaled=pca.fit_transform(X_scaled)
# plt.scatter(pca_scaled[:,0],pca_scaled[:,1],c=iris.target)
# plt.show()

## Agglomerative Clustering
## To construct a dendogram

##plot the dendogram
# plt.figure(figsize=(20,7))
# plt.title("Dendograms")

## create dendogram
sc.dendrogram(sc.linkage(pca_scaled,method='ward'))
# plt.title('Dendogram')
# plt.xlabel('Sample Index')
# plt.ylabel('Eucledian Distance')
# plt.show()


cluster=AgglomerativeClustering(n_clusters=2,metric='euclidean',linkage='ward')
cluster.fit(pca_scaled)
# plt.scatter(pca_scaled[:,0],pca_scaled[:,1],c=cluster.labels_)
# plt.show()


## silhouette score

silhouette_coefficients = []

# Notice you start at 2 clusters for silhouette coefficient
for k in range(2, 11):
    agglo = AgglomerativeClustering(n_clusters=k,metric='euclidean',linkage='ward')
    agglo.fit(X_scaled)
    score = silhouette_score(X_scaled, agglo.labels_)
    silhouette_coefficients.append(score)
## plotting silhouette score
plt.plot(range(2,11),silhouette_coefficients)
plt.xticks(range(2,11))
plt.xlabel("Number of Cluters")
plt.ylabel("Silhoutte Coeffecient")
plt.show()
