SkillCraft Technology Internship - Task 03

Cats vs Dogs Image Classification Using SVM

Internship

SkillCraft Technology Machine Learning Internship

Task

Task 03 - Implement a Support Vector Machine (SVM) to classify images of cats and dogs using a Kaggle dataset.

---

Objective

The objective of this project is to build a machine learning model using Support Vector Machine (SVM) to classify images into two categories:

- Cat
- Dog

---

Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Support Vector Machine (SVM)
- VS Code
- Kaggle Dataset

---

Dataset

The project uses a Kaggle Cats vs Dogs image dataset.

The dataset contains two classes:

- Cats
- Dogs

The dataset is not included in this GitHub repository because of its large size.

---

Project Structure

SKILLCRAFT_TASK_03/
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
├── task3_svm.py
├── README.md
└── .gitignore

The "dataset" folder is excluded from GitHub using ".gitignore".

---

Methodology

The following steps were performed:

1. Loaded the Cats and Dogs image dataset.
2. Converted images to grayscale.
3. Resized all images to 64 × 64 pixels.
4. Flattened the images into numerical feature vectors.
5. Normalized pixel values between 0 and 1.
6. Divided the dataset into training and testing sets.
7. Trained an SVM classifier using an RBF kernel.
8. Predicted the classes of test images.
9. Evaluated the model using accuracy, precision, recall and F1-score.
10. Tested sample cat and dog images individually.

---

Image Preprocessing

Each image is resized to:

64 × 64 pixels

The grayscale image contains:

64 × 64 = 4096 features

Pixel values are normalized from:

0 - 255

to:

0.0 - 1.0

---

Machine Learning Model

The model used in this project is:

Support Vector Machine (SVM)

Configuration:

Kernel: RBF
C: 1.0
Gamma: scale

---

Train-Test Split

The dataset is divided into:

80% - Training data
20% - Testing data

A fixed random state of "42" is used to make the split reproducible.

---

Results

The trained SVM model successfully classified the test images into Cat and Dog classes.

The program also displays sample test images and shows:

Actual Class
Predicted Class
Correct / Incorrect

Model Accuracy

Add the actual accuracy obtained when running the program:

Accuracy: 63.41%

---

Sample Testing

The program displays:

- 10 Cat test images
- 10 Dog test images

For every displayed image, the program shows:

Actual: Cat/Dog
Predicted: Cat/Dog
Result: Correct/Incorrect

---

How to Run

1. Install Python

Make sure Python is installed on your computer.

2. Install required libraries

Run:

pip install numpy opencv-python scikit-learn

3. Place the dataset

Create the following structure:

dataset/
├── cats/
└── dogs/

Place the corresponding images inside the folders.

4. Run the program

Open the project folder in VS Code and run:

python task3_svm.py

---

Conclusion

The Support Vector Machine model was successfully implemented for binary image classification of cats and dogs. Image preprocessing was performed by converting images to grayscale, resizing them to 64 × 64 pixels and normalizing their pixel values. The processed images were then used to train and evaluate an SVM classifier.

The project demonstrates the complete machine learning workflow from dataset preparation and preprocessing to model training, prediction and evaluation.

---

Internship

SkillCraft Technology

Task 03 - Machine Learning Internship
