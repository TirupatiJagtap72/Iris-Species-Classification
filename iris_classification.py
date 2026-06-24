from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()

X = iris.data
y = iris.target

model = DecisionTreeClassifier()

model.fit(X, y)

flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(flower)

print("Predicted Species:")
print(iris.target_names[prediction][0])