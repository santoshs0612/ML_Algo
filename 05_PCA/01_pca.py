import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
data = load_breast_cancer()
# print(data)
# print(data.keys())

df = pd.DataFrame(data['data'], columns=data['feature_names'])
# print(df.head())

# Standarization 
scaler = StandardScaler()
scaledData = scaler.fit_transform(df)
# print(scaledData)

# Applying Pca on the scaled data

pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaledData)
# print(pca_data.shape)
print(pca.explained_variance_)

# visualize the data 
plt.figure(figsize=(8,6))
plt.scatter(x=pca_data[:,0],y=pca_data[:,1],c=data['target'],cmap='plasma')
plt.xlabel("First PCA")
plt.ylabel("Second PCA")
plt.show()