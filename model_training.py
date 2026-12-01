from keras.src.layers import InputLayer, Flatten
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from pathlib import Path
from data_processing import process_raw_image_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

folder_path = Path("dataset")


x,y = process_raw_image_dataset(folder_path)

x_temp, x_test, y_temp, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
encoder = OneHotEncoder(sparse_output=False)
y_temp = encoder.fit_transform(y_temp.reshape(-1, 1))
y_test = encoder.transform(y_test.reshape(-1, 1))
x_train , x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.1, random_state=42)
## Basic model
layer_0 = InputLayer(input_shape=(224, 224))
layer1 = Dense(224, activation="relu")
layer2 = Dense(64, activation="relu")
output = Dense(15, activation="softmax")
model = Sequential([layer_0,Flatten(),layer1, layer2, output])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=32, epochs=100, validation_data=(x_val, y_val))


# Model Evaluation
# 1. Generate predictions on unseen data
y_pred = model.predict(x_val)

print(y_pred)

# # 2. Check overall accuracy
# print("Accuracy:", accuracy_score(y_val, y_pred))
#
# # 3. View precision, recall, and F1 per class
# print(classification_report(y_val, y_pred))
#
# # 4. Inspect false positives vs. false negatives
# print(confusion_matrix(y_val, y_pred))