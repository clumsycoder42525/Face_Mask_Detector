import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array

# Step 1: Load the trained model
try:
    # Make sure you have 'face_mask_detector_model.h5' in the same folder
    model = tf.keras.models.load_model('face_mask_detector_model.h5')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'face_mask_detector_model.h5' is in the current directory.")
    exit()

# Step 2: Set up class labels and colors
# The order must match your model's output
class_labels = ['mask_weared_incorrect', 'with_mask', 'without_mask']
colors = [(0, 255, 255), (0, 255, 0), (0, 0, 255)]  # Yellow, Green, Red

# Step 3: Initialize the webcam
try:
    # Use cv2.VideoCapture(0) for the default camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam. Please check your camera settings.")
    print("Webcam initialized. Press 'q' to quit.")
except IOError as e:
    print(f"Error initializing webcam: {e}")
    exit()

# Step 4: Loop to process each video frame using try...finally for clean exit
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame for the model
        preprocessed_frame = cv2.resize(frame, (224, 224))
        preprocessed_frame = img_to_array(preprocessed_frame)
        preprocessed_frame = np.expand_dims(preprocessed_frame, axis=0)
        preprocessed_frame = preprocessed_frame / 255.0  # Rescale pixel values

        # Get predictions
        predictions = model.predict(preprocessed_frame, verbose=0)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        predicted_label = class_labels[predicted_class_index]
        confidence = predictions[0][predicted_class_index] * 100

        # Draw the result on the frame
        text = f"{predicted_label}: {confidence:.2f}%"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[predicted_class_index], 2)

        # Show the video feed in a new window
        cv2.imshow('Real-Time Face Mask Detector', frame)

        # Press 'q' to quit the application
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Step 5: Clean up resources
    cap.release()
    cv2.destroyAllWindows()