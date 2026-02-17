import cv2
import os
import numpy as np

BASE_DIR = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection"
DATASETS = ["Training", "Testing", "test_manual"]
OUTPUT_DIR = os.path.join(BASE_DIR, "Processed_Data")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def preprocess_image(img_path):
    # Grayscale Conversion 
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Resize
    img = cv2.resize(img, (300, 300))

    # Noise Reduction
    img_gaussian = cv2.GaussianBlur(img, (5, 5), 0)
    img_median = cv2.medianBlur(img_gaussian, 5)
    img_bilateral = cv2.bilateralFilter(img_median, 9, 75, 75)

    # Histogram Equalization 
    hist_equalized = cv2.equalizeHist(img_bilateral)

    # CLAHE 
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(hist_equalized)

    #Image Sharpening 
    sharpening_kernel = np.array([[0, -1, 0],
                                  [-1, 5, -1],
                                  [0, -1, 0]])
    sharpened = cv2.filter2D(clahe_img, -1, sharpening_kernel)

    #Morphological Ops
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(sharpened, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    # Thresholding
    _, thresholded = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    #Normalization
    normalized = thresholded / 255.0

    return normalized


for dataset in DATASETS:
    dataset_path = os.path.join(BASE_DIR, dataset)

    if dataset == "test_manual":
        output_path = os.path.join(OUTPUT_DIR, dataset)
        os.makedirs(output_path, exist_ok=True)

        for file_name in os.listdir(dataset_path):
            img_path = os.path.join(dataset_path, file_name)
            processed = preprocess_image(img_path)
            if processed is not None:
                save_path = os.path.join(output_path, file_name)
                cv2.imwrite(save_path, (processed * 255).astype(np.uint8))

        print(f"✅ Processed {dataset}")

    else:
        for class_name in os.listdir(dataset_path):
            class_path = os.path.join(dataset_path, class_name)
            output_path = os.path.join(OUTPUT_DIR, dataset, class_name)
            os.makedirs(output_path, exist_ok=True)

            for file_name in os.listdir(class_path):
                img_path = os.path.join(class_path, file_name)
                processed = preprocess_image(img_path)
                if processed is not None:
                    save_path = os.path.join(output_path, file_name)
                    cv2.imwrite(save_path, (processed * 255).astype(np.uint8))

        print(f"✅ Processed {dataset}")

print("\n🎯 All images processed successfully and saved in 'Processed_Data/' folder!")
