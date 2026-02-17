import cv2
import numpy as np
import os


BASE_DIR = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection"
INPUT_DIR = os.path.join(BASE_DIR, "Processed_Data", "Training")   # preprocessed images
OUTPUT_DIR = os.path.join(BASE_DIR, "Segmented_Data_Analysis")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_tumor(image_path, save_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ Could not read {image_path}")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (300, 300))
    img = cv2.resize(img, (300, 300))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)


    _, brain_mask = cv2.threshold(enhanced, 10, 255, cv2.THRESH_BINARY)
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE,
                                  np.ones((7, 7), np.uint8), iterations=2)

    # K-means 
    Z = enhanced[brain_mask == 255].reshape((-1, 1)).astype(np.float32)
    K = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = centers.flatten()
    bright_idx = np.argmax(centers)

    full_mask = np.zeros_like(enhanced)
    full_mask[brain_mask == 255] = (labels.flatten() == bright_idx).astype(np.uint8) * 255

    # Remove the large continuous brain area
    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = gray.shape[0] * gray.shape[1]
    tumor_mask = np.zeros_like(full_mask)

    for c in contours:
        a = cv2.contourArea(c)
        if 500 < a < 0.12 * img_area:
            cv2.drawContours(tumor_mask, [c], -1, 255, -1)
#Clean small specks
    kernel = np.ones((3, 3), np.uint8)
    tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

#overlay 
    contours, _ = cv2.findContours(tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = img.copy()
    total_area = sum(cv2.contourArea(c) for c in contours)
    percent = (total_area / img_area) * 100

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cv2.drawContours(overlay, [c], -1, (0, 0, 255), 2)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(overlay, f"Tumor Area: {total_area:.0f}px ({percent:.2f}%)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imwrite(save_path, overlay)
    print(f"✅ {os.path.basename(image_path)} | Tumor Area: {total_area:.0f}px ({percent:.2f}%)")


for class_name in os.listdir(INPUT_DIR):
    class_path = os.path.join(INPUT_DIR, class_name)
    output_class_path = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    for file_name in os.listdir(class_path):
        img_path = os.path.join(class_path, file_name)
        save_path = os.path.join(output_class_path, file_name)
        analyze_tumor(img_path, save_path)

print("\n🎯 Tumor segmentation and analysis completed! Results saved in 'Segmented_Data_Analysis/' folder.")
