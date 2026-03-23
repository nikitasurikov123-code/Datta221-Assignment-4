from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify = y, random_state=42)

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("train_accuracy:", train_accuracy)
print("test_accuracy:", test_accuracy)

constrained_model = DecisionTreeClassifier(criterion="entropy",max_depth = 3, random_state=42)
constrained_model.fit(X_train, y_train)

constrained_train_pred = constrained_model.predict(X_train)
constrained_test_pred = constrained_model.predict(X_test)

constrained_train_accuracy = accuracy_score(y_train, constrained_train_pred)
constrained_test_accuracy = accuracy_score(y_test, constrained_test_pred)

print("constrained_train_accuracy:", constrained_train_accuracy)
print("constrained_test_accuracy:", constrained_test_accuracy)

importance = constrained_model.feature_importances_
names = data.feature_names

features_list = []

for i in range(len(names)):
    features_list.append((importance[i], names[i]))

features_list.sort(reverse=True)

for i in range(5):
    print(features_list[i][1], features_list[i][0])

#Controlling model complexity can help to reduce overfitting because by adding constraints like max_depth
#the model is simple, and also learns more noise, not just training data.

#Feature importance contributes to the interpretability because it shows which features have the biggest
#effect on the model, which makes it easier to see what the tree is using to separate classes from one another.