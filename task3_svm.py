import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
DATASET_DIR = "dataset"
IMAGE_SIZE = (64, 64)
categories = ["cats", "dogs"]
images = []
labels = []
filenames = []
print("=" * 70)
print("        CAT VS DOG CLASSIFICATION USING SVM")
print("=" * 70)
print("\nLoading images...")
for label, category in enumerate(categories):

    folder_path = os.path.join(
        DATASET_DIR,
        category
    )

    if not os.path.exists(folder_path):
        print("ERROR: Folder not found:", folder_path)
        continue

    print("\nLoading", category, "images...")

    for filename in os.listdir(folder_path):

        img_path = os.path.join(
            folder_path,
            filename
        )
        img = cv2.imread(
            img_path,
            cv2.IMREAD_GRAYSCALE
        )
        if img is None:
            continue
        img = cv2.resize(
            img,
            IMAGE_SIZE
        )
        img_flattened = img.flatten()

        images.append(img_flattened)

        labels.append(label)
        filenames.append(img_path)
print("\nImages loaded successfully!")
X = np.array(images)
y = np.array(labels)
filenames = np.array(filenames)
print("\nTotal images:", len(X))
print("Total cat images:", np.sum(y == 0))
print("Total dog images:", np.sum(y == 1))
X = X / 255.0
print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)
X_train, X_test, y_train, y_test, files_train, files_test = train_test_split(
    X,
    y,
    filenames,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("Training images:", len(X_train))
print("Testing images :", len(X_test))
print("\n" + "=" * 70)
print("TRAINING SVM MODEL")
print("=" * 70)
print("\nTraining SVM...")
print("Please wait...\n")
svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)
svm_model.fit(
    X_train,
    y_train
)
print("SVM training completed!")
print("\n" + "=" * 70)
print("PREDICTING ALL TEST IMAGES")
print("=" * 70)
y_pred = svm_model.predict(X_test)
cat_test_indices = []
dog_test_indices = []
for i in range(len(X_test)):

    if y_test[i] == 0:
        cat_test_indices.append(i)

    else:
        dog_test_indices.append(i)
print("\nTest cats:", len(cat_test_indices))
print("Test dogs:", len(dog_test_indices))
def show_image(
    image_path,
    actual_label,
    predicted_label,
    image_number,
    total_images
):
    image = cv2.imread(image_path)

    if image is None:
        print("Unable to open:", image_path)
        return
    display_image = cv2.resize(
        image,
        (500, 500)
    )
    if actual_label == predicted_label:

        result = "CORRECT"
        border_color = (0, 255, 0)

    else:

        result = "INCORRECT"
        border_color = (0, 0, 255)
    display_image = cv2.copyMakeBorder(
        display_image,
        60,
        100,
        5,
        5,
        cv2.BORDER_CONSTANT,
        value=border_color
    )
    cv2.putText(
        display_image,
        "Actual: " + actual_label,
        (20, 540),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    cv2.putText(
        display_image,
        "Predicted: " + predicted_label,
        (20, 575),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    cv2.putText(
        display_image,
        "Result: " + result,
        (20, 615),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        border_color,
        2
    )
    cv2.putText(
        display_image,
        f"Image {image_number}/{total_images}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    cv2.imshow(
        "SVM - Cat vs Dog Prediction",
        display_image
    )
    key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):

        cv2.destroyAllWindows()

        return False


    return True
print("\n")
print("=" * 70)
print("             TESTING CAT IMAGES")
print("=" * 70)
for count, i in enumerate(
    cat_test_indices,
    start=1
):

    actual_label = categories[y_test[i]]

    predicted_label = categories[y_pred[i]]

    image_path = files_test[i]
    print(
        f"Cat Test Image {count}/{len(cat_test_indices)} | "
        f"Actual: {actual_label} | "
        f"Predicted: {predicted_label} | "
        f"File: {os.path.basename(image_path)}"
    )
    continue_testing = show_image(
        image_path,
        actual_label,
        predicted_label,
        count,
        len(cat_test_indices)
    )


    if not continue_testing:
        break
cv2.destroyAllWindows()
print("\n")
print("=" * 70)
print("             TESTING DOG IMAGES")
print("=" * 70)
for count, i in enumerate(
    dog_test_indices,
    start=1
):

    actual_label = categories[y_test[i]]

    predicted_label = categories[y_pred[i]]

    image_path = files_test[i]
    print(
        f"Dog Test Image {count}/{len(dog_test_indices)} | "
        f"Actual: {actual_label} | "
        f"Predicted: {predicted_label} | "
        f"File: {os.path.basename(image_path)}"
    )
    continue_testing = show_image(
        image_path,
        actual_label,
        predicted_label,
        count,
        len(dog_test_indices)
    )


    if not continue_testing:
        break
cv2.destroyAllWindows()
accuracy = accuracy_score(
    y_test,
    y_pred
)
print("\n")
print("=" * 70)
print("             FINAL RESULTS")
print("=" * 70)
print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)
print("\n" + "=" * 70)
print("             TASK 03 COMPLETED")
print("=" * 70)