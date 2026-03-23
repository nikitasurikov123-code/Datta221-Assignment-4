import tensorflow as tf
from tensorflow.keras.layers import Dense, Conv2D,  MaxPooling2D, Flatten
from tensorflow.keras.datasets import fashion_mnist

from tensorflow.keras.models import Sequential

(X_train,y_train),(X_test,y_test) = fashion_mnist.load_data()

X_train = X_train / 255.0
X_test = X_test/255.0

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

model = Sequential()

model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(10, activation='softmax'))

model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])

model.fit(X_train, y_train, epochs = 16, batch_size = 32, verbose = 1)

accuracy =  model.evaluate(X_test, y_test)
print("Accuracy: ", accuracy)

#CNN's are preferred for images are they are able to learn patterns such as edges, textures, and shapes
#from the pixels.

#The convolution layer is learning visual features, which can later be used to tell apart different
#items of clothing, for example, a shirt and shorts.