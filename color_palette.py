import cv2
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# --- Step 1: Capture image from webcam ---
cam = cv2.VideoCapture(0)
print("Press SPACE to take a photo, ESC to exit.")

while True:
    ret, frame = cam.read()
    cv2.imshow("Camera", frame)
    key = cv2.waitKey(1)
    
    if key % 256 == 27:  # ESC
        cam.release()
        cv2.destroyAllWindows()
        exit()
    elif key % 256 == 32:  # SPACE
        img_name = "captured_photo.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Photo saved as {img_name}")
        break

cam.release()
cv2.destroyAllWindows()

# --- Step 2: Load image ---
img = Image.open(img_name)
img = img.resize((200, 200))  # Resize to speed up processing
img_data = np.array(img)
pixels = img_data.reshape(-1, 3)  # Flatten to (num_pixels, 3)

# --- Step 3: KMeans to find dominant colors ---
num_colors = 5
kmeans = KMeans(n_clusters=num_colors, random_state=42)
kmeans.fit(pixels)
colors = kmeans.cluster_centers_.astype(int)

# --- Step 4: Display palette ---
palette = np.zeros((50, 300, 3), dtype=np.uint8)
steps = 300 // num_colors
for i, color in enumerate(colors):
    palette[:, i*steps:(i+1)*steps, :] = color

plt.figure(figsize=(6, 2))
plt.imshow(palette)
plt.axis('off')
plt.title("Dominant Colors")
plt.show()

# --- Step 5: Save palette ---
palette_img = Image.fromarray(palette)
palette_img.save("palette.jpg")
print("Color palette saved as palette.jpg")
