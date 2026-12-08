# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## PROGRAM

### I) Load and Display Images
```python
import cv2
import matplotlib.pyplot as plt
```
```python
img1 = cv2.imread('image_01.png',0)
img2 = cv2.imread('image_02.png',0)
img3 = cv2.imread('image_03.png',0)
```
```python
plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(img2,cmap='gray');plt.title("With Glass")
```
```python
plt.subplot(132);plt.imshow(img1,cmap='gray');plt.title("Without sunglass")
```
```python
plt.subplot(133);plt.imshow(img3,cmap='gray');plt.title("Group Photo")
plt.show()
```
```python
img1_resized = cv2.resize(img1,(1000,1000))
img2_resized = cv2.resize(img2,(1000,1000))
img3_resized = cv2.resize(img3,(1000,1000))
```
```python

plt.figure(figsize=[20,20])
plt.subplot(132);plt.imshow(img2_resized,cmap='gray');plt.title("With Glass")
plt.subplot(133);plt.imshow(img3_resized,cmap='gray');plt.title("Group Photo")
plt.subplot(131);plt.imshow(img1_resized,cmap='gray');plt.title("Without sunglass")
plt.show()
```

### II) Load Haar Cascade Classifiers
```python
face_cascade = cv2.CascadeClassifier('./haarcascade_frontalface_default.xml')
```


### III) Perform Face Detection in Images
```python
def detect_face(img):

    face_img = img.copy()

    face_rects = face_cascade.detectMultiScale(face_img,1.3,5) # used to find out the location for face

    for (x,y,w,h) in face_rects:
        cv2.rectangle(face_img, (x,y), (x+w, y+h), (127,0,255), 10)
    return face_img
```
```python
img1_result = detect_face(img1_resized)
img2_result = detect_face(img2_resized)
img3_result = detect_face(img3_resized)

plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(img1_result,cmap='gray');plt.title('Person(Without Glass)');
plt.subplot(132);plt.imshow(img2_result,cmap='gray');plt.title('Person(With Glass)');
plt.subplot(133);plt.imshow(img3_result,cmap='gray');plt.title('Group of People');
plt.show()
```
```python
img1 = cv2.imread('image_01.png')
img2 = cv2.imread('image_02.png')
img3 = cv2.imread('image_03.png')

img1 = cv2.cvtColor(img1,cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2,cv2.COLOR_BGR2RGB)
img3 = cv2.cvtColor(img3,cv2.COLOR_BGR2RGB)
```

### IV) Perform Eye Detection in Images
```python
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
```
```python
def detect_eye(img):

    face_img = img.copy()

    face_rects = eye_cascade.detectMultiScale(face_img,1.5,5) # used to find out the location for face

    for (x,y,w,h) in face_rects:
        cv2.rectangle(face_img, (x,y), (x+w, y+h), (0,255,0), 2)
    return face_img
```
```python
img1_resized = cv2.resize(img1,(600,600))
img2_resized = cv2.resize(img2,(600,600))
img3_resized = cv2.resize(img3,(600,600))
```
```python
img1_result = detect_eye(img1_resized)
img2_result = detect_eye(img2_resized)
img3_result = detect_eye(img3_resized)

plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(img1_result);plt.title('Person(Without Glass)');
plt.subplot(132);plt.imshow(img2_result);plt.title('Person(With Glass)');
plt.subplot(133);plt.imshow(img3_result);plt.title('Group of People');
```

### V) Perform Face Detection on Real-Time Webcam Video

```python
cap = cv2.VideoCapture(0)

captured = False

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Can't receive frame")
        break

    result = detect_face(frame.copy())

    cv2.imshow("Face Detection Through Webcam", result)

    key = cv2.waitKey(10) & 0xFF

    # Press S to capture and close camera
    if key == ord('s'):
        cv2.imwrite("captured_photo.jpg", result)
        print("Photo captured successfully!")
        captured = True
        break

    # Press ESC to exit
    elif key == 27:
        print("Camera closed without capturing.")
        break

# Release camera and close all windows
cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)

# Display captured photo
if captured:
    img = cv2.imread("captured_photo.jpg")

    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Captured Photo with Face Detection")
    plt.axis("off")
    plt.show()
```


## OUTPUT

<img width="525" height="540" alt="image" src="https://github.com/user-attachments/assets/48f6f9b6-8783-4979-9a6a-f391da875cf0" />
<br>
<img width="273" height="293" alt="image" src="https://github.com/user-attachments/assets/7de5a559-c208-4ec0-9779-17913fdeae64" />
<br>
<img width="242" height="166" alt="image" src="https://github.com/user-attachments/assets/8a81affe-c51b-461e-8311-4f541c6ced3a" />
<br>
<img width="622" height="225" alt="image" src="https://github.com/user-attachments/assets/ede44f84-3c2c-428b-ae41-a2a2b4b1520a" />
<br>
<img width="617" height="218" alt="image" src="https://github.com/user-attachments/assets/edb80a63-1770-4b40-9734-5bca2410ecfe" />
<br>
<img width="626" height="222" alt="image" src="https://github.com/user-attachments/assets/c7332fa8-7784-4626-9849-fdf242f26d9b" />

<img width="628" height="522" alt="image" src="https://github.com/user-attachments/assets/724ff1b1-26e1-4a9c-ba98-23ec5b12ed29" />



