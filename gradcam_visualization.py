import tensorflow as tf
import numpy as np
import cv2, os, random, matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1️⃣ Load model and pick layer
# ---------------------------------------------------------
MODEL_PATH = "model_brain_tumor.h5"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✅ Model loaded successfully!")

print("\n📋 Model layers:")
for l in model.layers:
    print(" -", l.name, type(l).__name__)

LAST_CONV = "conv2d_2"        # <-- from your summary
print(f"\n🔍 Using last convolution layer: {LAST_CONV}")

# “Warm up” so tensors are built
_ = model(tf.random.normal((1,300,300,1)))

# Build Grad-CAM model straight from existing graph
grad_model = tf.keras.models.Model(
    inputs=model.input,
    outputs=[model.get_layer(LAST_CONV).output, model.output]
)

# ---------------------------------------------------------
# 2️⃣ Grad-CAM function
# ---------------------------------------------------------
def gradcam(img_path, grad_model, save_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"⚠️ Cannot read {img_path}")
        return False

    img_resized = cv2.resize(img,(300,300))
    x = np.expand_dims(img_resized/255.0,axis=(0,-1))

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x)
        idx = tf.argmax(preds[0])
        loss = preds[:, idx]

    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0,1,2))
    cam = np.maximum(np.sum(weights * conv_out[0], axis=-1), 0)
    cam /= cam.max() + 1e-8

    heat = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    heat = cv2.resize(heat,(img.shape[1],img.shape[0]))
    overlay = cv2.addWeighted(cv2.cvtColor(img,cv2.COLOR_GRAY2BGR),0.6,heat,0.4,0)

    os.makedirs(os.path.dirname(save_path),exist_ok=True)
    cv2.imwrite(save_path,overlay)
    return True

# ---------------------------------------------------------
# 3️⃣ Run on dataset
# ---------------------------------------------------------
BASE = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection\Segmented_Data_Analysis"
OUT  = r"C:\Users\HP\OneDrive\Desktop\New folder (2)\DIP_Project\Brain_Tumor_Detection\GradCAM_Output"
CLASSES = ["glioma","meningioma","pituitary","notumor"]

images=[]
for c in CLASSES:
    p=os.path.join(BASE,c)
    for f in os.listdir(p):
        if f.lower().endswith((".jpg",".jpeg",".png")):
            images.append((c,os.path.join(p,f)))

print(f"\n🧩 Found {len(images)} images.")
done=[]
for c,p in images:
    out=os.path.join(OUT,c,os.path.splitext(os.path.basename(p))[0]+"_gradcam.jpg")
    if gradcam(p,grad_model,out):
        done.append(out)
        print("✅",os.path.basename(p),"done")

print(f"\n✅ Grad-CAM completed for {len(done)} images.")

# ---------------------------------------------------------
# 4️⃣ Show 5 random results
# ---------------------------------------------------------
if done:
    for s in random.sample(done,min(5,len(done))):
        img=cv2.imread(s)
        plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        plt.title(os.path.basename(s))
        plt.axis("off")
        plt.show()
else:
    print("⚠️ No Grad-CAM images created.")
