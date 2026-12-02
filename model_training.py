from keras.src.layers import InputLayer, Flatten
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from pathlib import Path
from data_processing import process_raw_image_dataset
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.preprocessing import OneHotEncoder

folder_path = Path("dataset")


x,y,encoder = process_raw_image_dataset(folder_path)

x_temp, x_test, y_temp, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
y_test = encoder.transform(y_test.reshape(-1, 1))
y_temp = encoder.transform(y_temp.reshape(-1, 1))
x_train , x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.1, random_state=42)
## Basic model
layer_0 = InputLayer(input_shape=(224, 224))
layer1 = Dense(224, activation="relu")
layer2 = Dense(64, activation="relu")
output = Dense(15, activation="softmax")
model = Sequential([layer_0,Flatten(),layer1, layer2, output])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=32, epochs=10, validation_data=(x_val, y_val))


# Model Prediction
# 1. Generate predictions on unseen data
prediction = model.predict(x_val)
one_hot_prediction = np.zeros_like(prediction)
one_hot_prediction[np.arange(len(prediction)), prediction.argmax(axis=1)] = 1
# 2. Map back using your fitted encoder
predicted_labels = encoder.inverse_transform(one_hot_prediction)
