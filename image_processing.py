import cv2

def convert_image_greyscale(image_path):
    try:
        image = cv2.imread(image_path)
        return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    except Exception as ex:
        print(ex)

def show_image(image):
    try:
        cv2.imshow("image", image)
        cv2.waitKey(0)
    except Exception as ex:
        print(f"Error while rendering image: {ex}")