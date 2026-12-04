import numpy as np
import cv2
from matplotlib import pyplot as plt

I = cv2.imread('assignment1_material/mask.png')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

I_gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

I_gray_bin = np.where(I_gray > 127, 1, 0).astype(np.uint8)

n = 5
SE = np.ones((n, n), np.uint8)
I_eroded = cv2.erode(I_gray_bin, SE)
I_dilated = cv2.dilate(I_gray_bin, SE)

I_opening = cv2.dilate(cv2.erode(I_gray_bin, SE), SE)

I_closing = cv2.erode(cv2.dilate(I_gray_bin, SE), SE)

plt.subplot(2, 3, 1)
plt.imshow(I_gray_bin, cmap='gray')
plt.title("Original")

plt.subplot(2, 3, 2)
plt.imshow(I_eroded, cmap='gray')
plt.title("Eroded")

plt.subplot(2, 3, 3)
plt.imshow(I_dilated, cmap='gray')
plt.title("Dilated")

plt.subplot(2, 3, 4)
plt.imshow(I_opening, cmap='gray')
plt.title("Opening")

plt.subplot(2, 3, 5)
plt.imshow(I_closing, cmap='gray')
plt.title("Closing")

plt.tight_layout()
plt.show()

print("Question: Based on the results, which order of erosion and dilation operations produces opening and which closing?")
print("- Opening: First erosion, then dilatation")
print("- Closing: First dilatation, then erosion")

#######################################################################################
#######################################################################################

# Apartado b
I = cv2.imread('assignment1_material/bird.jpg')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

I_gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

I_mask = np.where(I_gray < 76, 0, 1).astype(np.uint8)

n = 20
SE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

I_closed = cv2.erode(cv2.dilate(I_mask, SE), SE)

I_cleaned = cv2.dilate(cv2.erode(I_closed, SE), SE)

plt.subplot(1, 3, 1)
plt.imshow(I_mask, cmap='gray')
plt.title("Initial mask")

plt.subplot(1, 3, 2)
plt.imshow(I_closed, cmap='gray')
plt.title("After closing")

plt.subplot(1, 3, 3)
plt.imshow(I_cleaned, cmap='gray')
plt.title(f"Final clean (n={n})")

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado c
def immask(I, mask):
    mask_3d = np.expand_dims(mask, axis=2)
    
    return I * mask_3d


I_resultado = immask(I, I_mask)

plt.subplot(1, 2, 1)
plt.imshow(I)
plt.title("Original image")

plt.subplot(1, 2, 2)
plt.imshow(I_resultado)
plt.title("Masked bird")

plt.show()

#######################################################################################
#######################################################################################

# Apartado d
I = cv2.imread('assignment1_material/eagle.jpg')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

I_gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

umbral_otsu, I_mask_255 = cv2.threshold(I_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

I_mask = (I_mask_255 / 255).astype(np.uint8)

esquinas = [I_mask[0, 0], I_mask[0, -1], I_mask[-1, 0], I_mask[-1, -1]]
if sum(esquinas) > 2:
    print("Fondo detectado en los bordes. Invirtiendo máscara automáticamente...")
    I_mask = 1 - I_mask

I_resultado = immask(I, I_mask)

plt.subplot(1, 3, 1)
plt.imshow(I)
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(I_mask, cmap='gray')
plt.title(f"Máscara (Otsu: {umbral_otsu})")

plt.subplot(1, 3, 3)
plt.imshow(I_resultado)
plt.title("Águila Enmascarada")

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado e
def immask_white(I, mask):
    mask_3d = np.expand_dims(mask, axis=2)
    
    resultado = (I * mask_3d) + (255 * (1 - mask_3d))
    return resultado.astype(np.uint8)

I = cv2.imread('assignment1_material/coins.jpg')

I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)
I_gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

_, I_mask_255 = cv2.threshold(I_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
I_mask = (I_mask_255 / 255).astype(np.uint8)

esquinas = [I_mask[0, 0], I_mask[0, -1], I_mask[-1, 0], I_mask[-1, -1]]
if sum(esquinas) > 2:
    I_mask = 1 - I_mask

SE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
I_mask_clean = cv2.morphologyEx(I_mask, cv2.MORPH_CLOSE, SE) # Cierra agujeros
I_mask_clean = cv2.morphologyEx(I_mask_clean, cv2.MORPH_OPEN, SE) # Borra ruido

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(I_mask_clean)

areas = stats[:, cv2.CC_STAT_AREA]

valid_labels = np.where((areas <= 700) & (np.arange(num_labels) > 0))[0]

final_mask = np.isin(labels, valid_labels).astype(np.uint8)

I_resultado = immask_white(I, final_mask)

plt.subplot(1, 3, 1)
plt.imshow(I_mask_clean, cmap='gray')
plt.title(f"Máscara Limpia ({num_labels - 1} monedas)")

plt.subplot(1, 3, 2)
plt.imshow(final_mask, cmap='gray')
plt.title(f"Máscara Filtrada (Área <= 700)\nQuedan {len(valid_labels)}")

plt.subplot(1, 3, 3)
plt.imshow(I_resultado)
plt.title("Resultado (Fondo Blanco)")

plt.tight_layout()
plt.show()