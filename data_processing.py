from pathlib import Path
import numpy as np
from sklearn.preprocessing import OneHotEncoder

from image_processing import convert_image_greyscale

def process_raw_image_dataset(path_to_raw_dataset):
    x = []
    y = []
    raw_labels = []
    directory = Path(path_to_raw_dataset)
    for directory_path in directory.iterdir():
        if directory_path.is_file():
            raise Exception("Directory should not contain any files")
        else:
            try:
                directory_name = directory_path.name
                converted_images = process_raw_image_directory(directory_path)
                raw_labels.append(directory_name)
                for converted_image in converted_images:
                    x.append(converted_image)
                    y.append(directory_name)

            except Exception as ex:
                print(f"Error processing {directory_path} directory will not be included: {ex}")
    label_encoder = OneHotEncoder(sparse_output=False)
    label_encoder.fit_transform(np.array(raw_labels).reshape(-1, 1))
    return np.array(x),np.array(y),label_encoder



def process_raw_image_directory(path_to_raw_dataset):
    directory = Path(path_to_raw_dataset)
    out = []
    for filepath in directory.iterdir():
        if filepath.is_file():
            try:
                converted_image = convert_image_greyscale(filepath)
                out.append(converted_image)
            except Exception as e:
                print(f"Error processing {filepath} this file will not be included: {e}")
        else:
            raise Exception("Input should not contain nested folders")
    return np.array(out)/255

