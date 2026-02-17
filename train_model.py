import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

BASE_DIR = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection\Processed_Data"
TRAIN_DIR = os.path.join(BASE_DIR, "Training")
TEST_DIR = os.path.join(BASE_DIR, "Testing")


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    shear_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(300, 300),
    batch_size=16,
    color_mode='grayscale',
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(300, 300),
    batch_size=16,
    color_mode='grayscale',
    class_mode='categorical',
    subset='validation',
    shuffle=True
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    TEST_DIR,
    target_size=(300, 300),
    batch_size=16,
    color_mode='grayscale',
    class_mode='categorical',
    shuffle=False
)

#CNN
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(300, 300, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(train_gen.num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20
)

test_loss, test_acc = model.evaluate(test_gen)
print(f"\n🎯 Test Accuracy: {test_acc*100:.2f}%")

model.save("model_brain_tumor.h5")
print("\n✅ Model saved as 'model_brain_tumor.h5'")

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.legend()
plt.tight_layout()
plt.show()




# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.applications import VGG16
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Flatten, Dropout
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
# import os


# # Correct paths based on your folder structure
# train_path = "Processed_Data/Training"
# val_path = "Processed_Data/Testing"
# test_path = "Processed_Data/test_manual"

# # Image parameters
# img_size = (300, 300)
# batch_size = 32

# # Data augmentation for training
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=25,
#     width_shift_range=0.2,
#     height_shift_range=0.2,
#     zoom_range=0.2,
#     shear_range=0.2,
#     horizontal_flip=True,
#     fill_mode='nearest'
# )

# val_datagen = ImageDataGenerator(rescale=1./255)
# test_datagen = ImageDataGenerator(rescale=1./255)

# # Data generators
# train_set = train_datagen.flow_from_directory(
#     train_path,
#     target_size=img_size,
#     batch_size=batch_size,
#     class_mode='categorical',
#     color_mode='rgb'
# )

# val_set = val_datagen.flow_from_directory(
#     val_path,
#     target_size=img_size,
#     batch_size=batch_size,
#     class_mode='categorical',
#     color_mode='rgb'
# )

# test_set = test_datagen.flow_from_directory(
#     test_path,
#     target_size=img_size,
#     batch_size=1,
#     class_mode='categorical',
#     color_mode='rgb',
#     shuffle=False
# )

# # Load pretrained VGG16 base
# base_model = VGG16(weights='imagenet', include_top=False, input_shape=(300, 300, 3))

# # Freeze base layers
# for layer in base_model.layers:
#     layer.trainable = False

# # Build model
# model = Sequential([
#     base_model,
#     Flatten(),
#     Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
#     Dropout(0.5),
#     Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
#     Dropout(0.4),
#     Dense(4, activation='softmax')
# ])

# # Compile model
# model.compile(optimizer=Adam(learning_rate=0.0001),
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])

# # Callbacks
# callbacks = [
#     EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
#     ModelCheckpoint("best_model_brain_tumor.keras", save_best_only=True)
# ]

# # Model summary
# model.summary()

# # Train model
# history = model.fit(
#     train_set,
#     validation_data=val_set,
#     epochs=25,
#     callbacks=callbacks
# )

# # # --------------------------
# # #  Train the Model
# # # --------------------------
# # history = model.fit(
# #     train_set,
# #     validation_data=val_set,
# #     epochs=20,
# #     callbacks=[checkpoint]
# # )

# # # --------------------------
# # #  Save Training History for Evaluation
# # # --------------------------
# # import numpy as np
# # np.save("training_history.npy", history.history)


# # Evaluate
# test_loss, test_acc = model.evaluate(test_set)
# print(f"\n🎯 Test Accuracy: {test_acc * 100:.2f}%")

# # Save final model
# model.save("model_brain_tumor_vgg16.keras")
# print("\n✅ Model saved as 'model_brain_tumor_vgg16.keras'")
