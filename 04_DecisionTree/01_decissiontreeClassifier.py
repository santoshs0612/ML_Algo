import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import accuracy_score,classification_report
iris=load_iris()
df=sns.load_dataset('iris')
print(df.head())

#independent feature and dependent features
X=df.iloc[:,:-1]
y=iris.target
# print(y)
### train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

## Postpruning
treemodel=DecisionTreeClassifier(max_depth=2)
treemodel.fit(X_train,y_train)

plt.figure(figsize=(15,10))
tree.plot_tree(treemodel,filled=True)

#prediction
y_pred=treemodel.predict(X_test)

score = accuracy_score(y_pred,y_test)
print(score)
print(classification_report(y_pred,y_test))
