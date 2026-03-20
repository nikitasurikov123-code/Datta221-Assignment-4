from sklearn.datasets import load_breast_cancer
import numpy as np

#load dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("X.shape:", X.shape)
print("y.shape:", y.shape)

number_of_Xsamples = (y == 0).sum()
number_of_ysamples = (y == 1).sum()

print("number of X samples:", number_of_Xsamples)
print("number of y samples:", number_of_ysamples)

#The dataset is not perfectly balanced because there are more y samples than X samples.

#Class balance is important because if you're training a model and one class has more prevalence than others,
#then the model might get used to predicting the class that is more common, more often.


