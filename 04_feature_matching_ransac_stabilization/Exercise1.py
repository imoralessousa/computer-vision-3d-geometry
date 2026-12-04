import numpy as np
import cv2
import matplotlib.pyplot as plt
from auxiliar import *

# Apartado a

def hessian_points(I, sigma, thresh=0.28, k_size=15):
    if len(I.shape) == 3:
        I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    else:
        I_gray = I.copy()

    I_gray = I_gray.astype(np.float64)
    if I_gray.max() > 1.0:
        I_gray = I_gray / 255.0

    I_xx, I_yy, I_xy = second_der(I_gray, sigma)

    det_H = (I_xx * I_yy) - (I_xy ** 2)

    det_max = np.max(det_H)
    if det_max > 0:
        det_norm = det_H / det_max
    else:
        det_norm = np.zeros_like(det_H)

    k = np.ones((k_size, k_size), dtype=np.float64)
    local_max = cv2.dilate(det_norm, k)

    mask = (det_norm == local_max) & (det_norm > thresh)
    y_pts, x_pts = np.where(mask)

    return det_H, x_pts, y_pts


def plot_hessian_points(I_rgb, x_pts, y_pts, title=''):
    plt.imshow(I_rgb)
    plt.plot(x_pts, y_pts, 'yo', markersize=1.5)
    plt.title(title)
    plt.axis('off')


I = cv2.imread('assignment4_material/data/graf/graf_a.jpg')
I_rgb = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)
sigmas = [0.5, 1, 2]
thresh = 0.28

for i, sigma in enumerate(sigmas):
    det_H, x_pts, y_pts = hessian_points(I, sigma=sigma, thresh=thresh, k_size=15)

    plt.subplot(2, 3, i + 1)
    plt.imshow(det_H, cmap='gray')
    plt.title(f'sigma = {sigma}')
    plt.axis('off')

    plt.subplot(2, 3, i + 4)
    plot_hessian_points(I_rgb, x_pts, y_pts)

plt.tight_layout()
plt.show()

print("What kind of structures in the image are detected by the algorithm?")
print("They detect the intensity curvature from 2 ortogonals directions. It detects blobs and corners")
print()
print("How does the parameter σ affect the result?")
print("It determines the size of the gaussian filter applied before derivating")
print("With small sigma it preserves high frecuency details and with big sigma it smooths small variations and the noise")
print()


#######################################################################################
#######################################################################################

# Apartado b

def harris_points(I, sigma, thresh=0.15, alpha=0.06, k_size=17):
    if len(I.shape) == 3:
        I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    else:
        I_gray = I.copy()

    I_gray = I_gray.astype(np.float64)
    if I_gray.max() > 1.0:
        I_gray = I_gray / 255.0

    I_x, I_y = image_der(I_gray, sigma)

    sigma_tilde = 1.6 * sigma
    C_xx = gaussfilter(I_x ** 2, sigma_tilde)
    C_yy = gaussfilter(I_y ** 2, sigma_tilde)
    C_xy = gaussfilter(I_x * I_y, sigma_tilde)

    det_C = (C_xx * C_yy) - (C_xy ** 2)
    trace_C = C_xx + C_yy
    R = det_C - alpha * (trace_C ** 2)

    R_max = np.max(R)
    if R_max > 0:
        R_norm = R / R_max
    else:
        R_norm = np.zeros_like(R)

    k = np.ones((k_size, k_size), dtype=np.float64)
    local_max = cv2.dilate(R_norm, k)

    mask = (R_norm == local_max) & (R_norm > thresh)
    y_pts, x_pts = np.where(mask)

    return R, x_pts, y_pts


I = cv2.imread('assignment4_material/data/graf/graf_a.jpg')
I_rgb = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)
sigmas = [0.5, 1, 2]
thresh = 0.05

for i, sigma in enumerate(sigmas):
    R, x_pts, y_pts = harris_points(I, sigma=sigma, thresh=thresh, alpha=0.06, k_size=17)

    plt.subplot(2, 3, i + 1)
    plt.imshow(R, cmap='gray')
    plt.title(f'sigma = {sigma}')
    plt.axis('off')

    plt.subplot(2, 3, i + 4)
    plot_hessian_points(I_rgb, x_pts, y_pts)

plt.tight_layout()
plt.show()

# Comparacion Hessian vs Harris
_, x_hess, y_hess = hessian_points(I, sigma=1.0, thresh=0.28, k_size=15)
_, x_harr, y_harr = harris_points(I, sigma=1.0, thresh=0.15, alpha=0.06, k_size=17)

plt.subplot(1, 2, 1)
plot_hessian_points(I_rgb, x_hess, y_hess, title='Hessian (sigma=1)')

plt.subplot(1, 2, 2)
plot_hessian_points(I_rgb, x_harr, y_harr, title='Harris (sigma=1)')

plt.tight_layout()
plt.show()