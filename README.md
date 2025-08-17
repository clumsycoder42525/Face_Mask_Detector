

#### **Face Mask Detection**

A real-time face mask detection system built using Python, TensorFlow, and OpenCV. This project was developed to classify whether a person is wearing a mask, not wearing a mask, or wearing it incorrectly, with live webcam inference.

-----

### **Key Features**

  * **Real-time Inference:** Uses a trained model to make live predictions from a webcam feed.
  * **Custom CNN Model:** A Convolutional Neural Network trained to classify faces with over 96% accuracy.
  * **OpenCV Integration:** Utilizes OpenCV for video stream handling and displaying results.
  * **End-to-End Workflow:** Covers the complete machine learning lifecycle from data acquisition and model training to local deployment.

-----

### **Technologies Used**

  * `Python`
  * `TensorFlow`
  * `Keras`
  * `OpenCV`
  * `Numpy`

-----

### **How to Run the Project Locally**

#### **1. Prerequisites**

Make sure you have Python installed. Then, install the required libraries:

```bash
pip install tensorflow opencv-python numpy
```

#### **2. Clone the Repository**

Clone this project to your local machine:

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

#### **3. Place the Trained Model**

Download the `face_mask_detector_model.h5` file and place it in the project directory.

#### **4. Run the Code**

Run the main Python file to start the webcam feed and real-time detection:

```bash
python main.py
```

**Press `q` on the webcam window to exit.**

-----

### **Project Insights**

This project provided key learnings in building and deploying a machine learning model for a real-world application. While the model showed high accuracy during training, challenges like varying lighting and backgrounds were observed during live testing, which is a crucial aspect of model generalization.

-----

### **License**

This project is licensed under the MIT License.

