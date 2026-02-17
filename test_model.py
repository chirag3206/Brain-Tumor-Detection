import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os


model = tf.keras.models.load_model("model_brain_tumor.h5")

class_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']

test_folder = "Processed_Data/test_manual"

for img_name in os.listdir(test_folder):
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(test_folder, img_name)

        img = image.load_img(img_path, target_size=(300, 300), color_mode='grayscale')
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0  # Normalize

        predictions = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100

        print(f"🧠 Image: {img_name}")
        print(f"➡️ Predicted Class: {class_labels[predicted_class]}")
        print(f"📊 Confidence: {confidence:.2f}%")
        print("-" * 50)
