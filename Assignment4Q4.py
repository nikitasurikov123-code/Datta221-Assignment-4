from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify = y, random_state=42)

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

#Feature scaling is necessary because it is used to make training data more stable by scaling the model,
#it helps the model train more effectively.

#An epoch is a complete pass through the entire training dataset. When trainig, during each epoch, the model
#gets to see all training data.
