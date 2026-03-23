from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify = y, random_state=42)


d_model = DecisionTreeClassifier(criterion="entropy", max_depth = 3, random_state=42)
d_model.fit(X_train, y_train)

d_test_pred = d_model.predict(X_test)

d_matrix = confusion_matrix(y_test, d_test_pred)
print("Decision tree confusion matrix: ", d_matrix)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential()
model.add(Dense(16, activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train_scaled, y_train, epochs = 100, batch_size = 32, verbose = 0)

train_pred = model.predict(X_train_scaled, verbose = 0)
test_pred = model.predict(X_test_scaled, verbose = 0)

train_pred = (train_pred > 0.5).astype(int)
test_pred = (test_pred > 0.5).astype(int)


train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

print("train_accuracy:", train_accuracy)
print("test_accuracy:", test_accuracy)

matrix = confusion_matrix(y_test, test_pred)
print("Neural network confusion matrix: ", matrix)

#I prefer the neural network because it seems more advanced as it can learn more complex patterns within data,
#which would result in better overall performance.

#An advantage for NN is that they are more complex, a disadvantage is that they are harder to understand and interpret
#An advantage of a decision tree is that they are easy to interpret, a disadvantage is that they are more prone to
#overfitting