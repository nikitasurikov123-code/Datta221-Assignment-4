from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,stratify = y, random_state=42)

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("train_accuracy:", train_accuracy)
print("test_accuracy:", test_accuracy)

#Entropy represents the measure of uncertainty in data.

#Since the training accuracy is higher than the test accuracy, this could suggest overfitting as
#the model learned the training data well, but the test suggests that it doesn't generalize as well
#when introduced to new data.

