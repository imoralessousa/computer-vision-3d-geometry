import numpy as np
import cv2
import matplotlib.pyplot as plt

# Apartado b

f = 0.0025 
T = 0.12    

pz = np.linspace(0.1, 5.0, 100)
d = (f * T) / pz

plt.plot(pz, d * 1000)
plt.xlabel('Distance pz [m]')
plt.ylabel('Disparity d [mm]')
plt.title('Disparity vs Distance')
plt.grid(True)
plt.show()

#######################################################################################
#######################################################################################

# Apartado d

def calculate_ncc(X, Y):
    X_media = np.mean(X)
    Y_media = np.mean(Y)
    X_diff = X - X_media
    Y_diff = Y - Y_media
    denom = np.sqrt(np.sum(X_diff ** 2) * np.sum(Y_diff ** 2))
    if denom == 0:
        return -1.0
    return np.sum(X_diff * Y_diff) / denom


def calculate_disparity(I1, I2, patch_size=10, max_disp=40):
    h, w = I1.shape
    half = patch_size // 2
    disp = np.zeros((h, w), dtype=np.float64)

    for y in range(half, h - half):
        for x in range(half, w - half):
            patch1 = I1[y - half:y + half, x - half:x + half]

            best_ncc = -1.0
            best_x2 = x

            x_min = max(half, x - max_disp)
            for x2 in range(x_min, x + 1):
                patch2 = I2[y - half:y + half, x2 - half:x2 + half]
                ncc = calculate_ncc(patch1, patch2)
                if ncc > best_ncc:
                    best_ncc = ncc
                    best_x2 = x2

            disp[y, x] = x - best_x2

    return disp


I_left = cv2.imread('assignment5_material/data/disparity/office_left.png', cv2.IMREAD_GRAYSCALE)
I_right = cv2.imread('assignment5_material/data/disparity/office_right.png', cv2.IMREAD_GRAYSCALE)

# Reducimos al 50% para que no tarde demasiado
I_left_small = cv2.resize(I_left, (0, 0), fx=0.5, fy=0.5).astype(np.float64)
I_right_small = cv2.resize(I_right, (0, 0), fx=0.5, fy=0.5).astype(np.float64)

disp_map = calculate_disparity(I_left_small, I_right_small, patch_size=10, max_disp=40)

plt.subplot(1, 2, 1)
plt.imshow(I_left_small, cmap='gray')
plt.title('Left image')

plt.subplot(1, 2, 2)
plt.imshow(disp_map, cmap='gray')
plt.title('Disparity map (patch size 10)')

plt.tight_layout()
plt.show()

print("Is the disparity estimated well for all pixels? If not, what are the characteristics of pixels with more consistent disparity estimation?")
print("No, it is not estimated well for all pixels. It fails in uniform regions without texture, repeated patterns, and occluded areas near object borders.")
print("Pixels with more consistent disparity are located in textured regions, edges, and corners with high local contrast, where the patch is unique and easy to match.")
print()