from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
X,y=make_moons(n_samples=250,noise=0.05)

# print(X)
## PLot
# plt.scatter(X[:,0],X[:,1])
# plt.show()


##feature scaling(Standard Scaling)

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
# print(X_scaled)

dbcan=DBSCAN(eps=0.3)
dbcan.fit(X_scaled)
DBSCAN(eps=0.3)
# print(dbcan.labels_)

plt.scatter(X[:,0],X[:,1],c=dbcan.labels_)

plt.scatter(X[:,0],X[:,1],c=y)
plt.show()
