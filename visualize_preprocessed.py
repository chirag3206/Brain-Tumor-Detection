import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random


BASE_DIR = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection"
DATASET_PATH = os.path.join(BASE_DIR, "Processed_Data", "Training")  

def visualize_samples(dataset_path, num_samples=3):
    class_names = os.listdir(dataset_path)
    class_names = [c for c in class_names if os.path.isdir(os.path.join(dataset_path, c))]

    print("Classes found:", class_names)
    plt.figure(figsize=(15, 6))

    for i, class_name in enumerate(class_names):
        class_folder = os.path.join(dataset_path, class_name)
        images = os.listdir(class_folder)
        sample_images = random.sample(images, min(num_samples, len(images)))

        for j, img_name in enumerate(sample_images):
            img_path = os.path.join(class_folder, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            plt.subplot(len(class_names), num_samples, i*num_samples + j + 1)
            plt.imshow(img, cmap='gray')
            plt.axis('off')
            plt.title(class_name)

    plt.tight_layout()
    plt.show()


def check_image_statistics(dataset_path):
    print("\n📊 Checking image statistics...\n")
    for class_name in os.listdir(dataset_path):
        class_folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_folder):
            continue

        sample_img = cv2.imread(os.path.join(class_folder, os.listdir(class_folder)[0]), cv2.IMREAD_GRAYSCALE)
        print(f"{class_name}: shape = {sample_img.shape}, mean pixel = {np.mean(sample_img):.2f}, std = {np.std(sample_img):.2f}")


if __name__ == "__main__":
    print("🧠 Visualizing Preprocessed Images...\n")
    visualize_samples(DATASET_PATH)
    check_image_statistics(DATASET_PATH)
