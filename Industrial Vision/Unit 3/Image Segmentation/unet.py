import numpy as np
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. Synthetic Medical Dataset (Cell/Lesion-like blobs & binary masks)
def generate_medical_data(n_samples=60, img_size=128):
    X = np.zeros((n_samples, img_size, img_size, 1), dtype=np.float32)
    Y = np.zeros((n_samples, img_size, img_size, 1), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(img_size), np.arange(img_size))
    
    for i in range(n_samples):
        # Background tissue noise
        img = np.random.normal(0.2, 0.05, (img_size, img_size))
        mask = np.zeros((img_size, img_size))
        for _ in range(np.random.randint(2, 5)):
            cx, cy = np.random.randint(25, img_size - 25, size=2)
            r = np.random.randint(8, 18)
            blob = ((grid_x - cx)**2 + (grid_y - cy)**2) <= r**2
            img[blob] += np.random.uniform(0.4, 0.6)
            mask[blob] = 1.0
        X[i, ..., 0] = np.clip(img, 0, 1)
        Y[i, ..., 0] = mask
    return X, Y

X_train, Y_train = generate_medical_data(60)
X_test, Y_test = generate_medical_data(5)

# 2. Build U-Net Architecture
def build_unet(input_shape=(128, 128, 1)):
    inputs = layers.Input(input_shape)
    
    # Encoder
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    p1 = layers.MaxPooling2D()(c1)
    
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    p2 = layers.MaxPooling2D()(c2)
    
    # Bottleneck
    b = layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    
    # Decoder + Skip Connections
    u1 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(b)
    u1 = layers.Concatenate()([u1, c2])
    c3 = layers.Conv2D(32, 3, activation='relu', padding='same')(u1)
    
    u2 = layers.Conv2DTranspose(16, 2, strides=2, padding='same')(c3)
    u2 = layers.Concatenate()([u2, c1])
    c4 = layers.Conv2D(16, 3, activation='relu', padding='same')(u2)
    
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c4)
    return models.Model(inputs, outputs)

model = build_unet()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, Y_train, epochs=12, batch_size=8, verbose=0)

# 3. Predict & Calculate Dice Score
preds = (model.predict(X_test, verbose=0) > 0.5).astype(np.float32)
intersection = np.sum(preds * Y_test)
dice = (2. * intersection) / (np.sum(preds) + np.sum(Y_test) + 1e-7)

print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
print(f"Test Set Dice Coefficient: {dice:.4f}")

# 4. Visualize Result
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow(X_test[0, ..., 0], cmap='gray'); ax[0].set_title("Simulated Scan")
ax[1].imshow(Y_test[0, ..., 0], cmap='gray'); ax[1].set_title("Ground Truth")
ax[2].imshow(preds[0, ..., 0], cmap='gray'); ax[2].set_title("U-Net Prediction")
for a in ax: a.axis('off')
plt.tight_layout()
plt.savefig("output/unet_medical_result.png")
