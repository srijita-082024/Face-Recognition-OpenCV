import cv2
import os

# Load the Haar cascade file for face detection
haar_file = "haarcascade_frontalface_default.xml"

# All the faces data will be present in this folder
datasets = "datasets"

# This is the sub-data set folder name
sub_data = "srijita"

# Create the directory for storing images if it doesn't exist
path = os.path.join(datasets, sub_data)
if not os.path.isdir(path):
    os.makedirs(path)  # Use makedirs to create any intermediate directories

# Defining the size of images
(width, height) = (130, 100)

# '0' is used for the default webcam
face_cascade = cv2.CascadeClassifier(haar_file)
webcam = cv2.VideoCapture(0)

# The program loops until it has 30 images of the face.
count = 1
while count <= 30:  # Ensure 30 images are captured
    ret, im = webcam.read()  # Use 'ret' to check if the frame was captured successfully
    if not ret:
        print("Failed to capture image")
        break  # Exit if the frame was not captured

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)

    # Check if faces are detected
    if len(faces) > 0:
        for x, y, w, h in faces:
            cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
            face = gray[y : y + h, x : x + w]
            face_resize = cv2.resize(face, (width, height))
            cv2.imwrite(
                os.path.join(path, f"{count}.png"), face_resize
            )  # Use f-string for formatting
            count += 1  # Increment count only when an image is saved

    cv2.imshow("OpenCV", im)
    key = cv2.waitKey(10)
    if key == 27:  # Exit if 'ESC' is pressed
        break

# Release the webcam and destroy all OpenCV windows
webcam.release()
cv2.destroyAllWindows()
