import numpy as np
import cv2
from matplotlib import pyplot as plt

# Apartado a
I = cv2.imread('assignment1_material/umbrellas.jpg')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB) # opencv uses BGR channel
plt.imshow(I)
plt.show()

#######################################################################################
#######################################################################################

# Apartado b
# 1. We convert the image to float64 to avoid overflow
I_float = I.astype(np.float64)

# 2. We separate the channels
R = I_float[:, :, 0]
G = I_float[:, :, 1]
B = I_float[:, :, 2]

# 3. We calculate the average
I_gray = (R + G + B) / 3

# 4. We show the image in grayscale
plt.imshow(I_gray, cmap='gray') #We do this to convert from 3d to 2d
plt.title("Grayscale")
plt.show()

#######################################################################################
#######################################################################################

# Apartado c
# 1. We cut the image
# I[rows, columns, channel].
cutout = I[130:260, 240:450, 1]

# 2. We use subplot
# plt.subplot(filas, columnas, índice_activo)
plt.subplot(1, 2, 1) 
plt.imshow(I)
plt.title("Original image")


plt.subplot(1, 2, 2) 
plt.imshow(cutout, cmap='gray')
plt.title("Green channel")

plt.show()

# Question
print("Why would you use different color maps?")
print("Because each type of data has a visual structure and it is better to difference one from other")

#######################################################################################
#######################################################################################

# Apartado d
I_invert = np.copy(I)

region = I_invert[130:260, 240:450]

I_invert[130:260, 240:450] = 255 - region

plt.imshow(I_invert)
plt.title("Inverted region")
plt.show()

# Question
print()
print("How is inverting a grayscale value defined?")
print("Is defined as changing each pixel intensity with its opposite / complementary")

#######################################################################################
#######################################################################################

# Apartado e
I_gray_cv = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

I_gray_norm = I_gray_cv.astype(np.float64) / 255.0

I_oscura = I_gray_norm * 0.3

plt.subplot(1, 3, 1)
plt.imshow(I_oscura, cmap='gray')
plt.title("Normal")

plt.subplot(1, 3, 2)
plt.imshow(I_oscura, cmap='gray', vmin=0, vmax=1)
plt.title("vmin=0, vmax=1")

plt.subplot(1, 3, 3)
plt.imshow(I_gray_norm, cmap='gray', vmin=0, vmax=1)
plt.title("Original gray")

plt.show()