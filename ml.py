from sklearn import tree
# features = [[140, 1], [130, 1], [150, 0], [170, 0]]
# labels = [0, 0, 1, 1]
# skc = tree.DecisionTreeClassifier()
# skc = skc.fit(features, labels)
# print(skc.predict([[140, 1]]))

#-----------------------------------------------
# 1. Iris problem (simple)
#-----------------------------------------------
from sklearn.datasets import load_iris
import numpy as np
iris = load_iris()
# print (iris.target)
# print (iris.data)
# print (iris.feature_names)
# print (iris.target_names)
# print (iris.data[0])
# print (iris.target[0])
# for i in range(len(iris.target)):
#     print("Example %d: label %s, features %s" %(i, iris.target[i], iris.data[i]))

test_idx = [0, 50, 100]
# training data
train_target = np.delete(iris.target, test_idx)
train_data = np.delete(iris.data, test_idx, axis=0)
# testing data
test_target = iris.target[test_idx]
test_data = iris.data[test_idx]

classifier = tree.DecisionTreeClassifier()
classifier.fit(train_data, train_target)

# print(test_target)
# print(classifier.predict(test_data))

# visualize the decision tree
import matplotlib.pyplot as plt

# plt.figure(figsize=(12,8))

# tree.plot_tree(
#     classifier,
#     feature_names=iris.feature_names,
#     class_names=iris.target_names,
#     filled=True
# )

# plt.savefig("iris.png")
# plt.show()

#-----------------------------------------------
# 2. Dog problem (feature identification)
#-----------------------------------------------
import matplotlib.pyplot as plt
import numpy as np

greyhounds = 500
labradors = 500
grey_height = 28 + 4 * np.random.randn(greyhounds)
lab_height = 24 + 4 * np.random.randn(labradors)

# plt.hist([grey_height, lab_height], stacked = True, color=['r', 'b'])
# plt.show()

#------------------------------------------------
# 3. Iris problem (advanced decision tree)
#------------------------------------------------
from sklearn import datasets
iris = datasets.load_iris()
X = iris.data
y = iris.target

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

from sklearn import tree
my_classifier = tree.DecisionTreeClassifier()
my_classifier.fit(X_train, y_train)
Tree_prediction = my_classifier.predict(X_test)

from sklearn.metrics import accuracy_score
print("Decision Tree Accuracy: ", accuracy_score(y_test, Tree_prediction))


#-----------------------------
# K-Nearest Neighbors
# 1. Choose K: You decide on the number of neighbors k the algorithm should look at (e.g., K=3 or K=5)
# 2. Calculate Distance: It calculates the distance (typically using Euclidean, Manhattan, or Minkowski distance) between a new, unclassified data point and all points in your dataset.
# 3. Find Neighbors: It isolates the K points in the training dataset that are closest to the new point.
# 4. Majority Vote: It assigns the new data point to the category that appears most frequently among those K neighbors.
#------------------------------
from sklearn.neighbors import KNeighborsClassifier
my_classifier = KNeighborsClassifier()
my_classifier.fit(X_train, y_train)
K_prediction = my_classifier.predict(X_test)
print("K-Nearest Neighbors Accuracy: ", accuracy_score(y_test, K_prediction))

#-----------------------------
# buidling a simple KNN from scratch
#-----------------------------
from scipy.spatial import distance
def euc(a, b):
    return distance.euclidean(a, b)

class scrappyKNN():
    def fit (self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        pass 
    def predict(self, X_test):
        predictions = []
        for row in X_test:
            label = self.closest(row)
            predictions.append(label)
        return predictions
    def closest(self, row):
        best_dist = euc(row, self.X_train[0])
        best_index = 0 
        for i in range (1, len(self.X_train)):
            dist = euc(row, self.X_train[i])
            if dist < best_dist:
                best_dist = dist
                best_index = i
        return self.y_train[best_index]
    
my_classifier = scrappyKNN()
my_classifier.fit(X_train, y_train)
my_prediction = my_classifier.predict(X_test)
print("Scrappy KNN Accuracy: ", accuracy_score(y_test, my_prediction))
