from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler,LabelEncoder

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv("Loan_Default.csv")

print(df.head())
print(df.shape)

# Check for Null Values
print(df.isnull().sum())

# Convert the Previous to numerical values using LabelEncoder
label_encoder = LabelEncoder()
df["PreviousDefault"] = label_encoder.fit_transform(df["PreviousDefault"])
df["HomeOwnership"] = label_encoder.fit_transform(df["HomeOwnership"])

# Create the X and y
X = df.drop("Default",axis=1)
Y = df["Default"]

# Create the Split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# Scale the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create the model 

model = MLPClassifier(hidden_layer_sizes=(10,10,10),
                      max_iter=1000,
                      activation='relu',
                      solver='adam',
                      random_state=42,
                      validation_fraction=0.1,
                      early_stopping=True)

# Fit the model
model.fit(X_train,Y_train)

# Make Predictions
Y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(Y_test,Y_pred)
confusion = confusion_matrix(Y_test,Y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", confusion)

# Calculate precision, recall and f1-score
from sklearn.metrics import classification_report
report = classification_report(Y_test,Y_pred)
print("Classification Report:\n", report)

# Plot training loss and accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(model.loss_curve_)
plt.title("Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(model.validation_scores_)
plt.title("Validation Accuracy")
plt.xlabel("Iterations")
plt.ylabel("Accuracy")

plt.show()

