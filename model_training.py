import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from pathlib import Path
from data_processing import process_raw_image_dataset
from sklearn.preprocessing import LabelEncoder
from image_processing import show_image
from image_processing import *

folder_path = Path("dataset")


x,y = process_raw_image_dataset(folder_path)
encoder = LabelEncoder()
encoder.fit(y)
encoded_y = encoder.transform(y)


## Basic model
# model = Sequential()
# layer1 = Dense(64, activation="relu")
# layer2 = Dense(64, activation="relu")
# output = Dense(1, activation="sigmoid")