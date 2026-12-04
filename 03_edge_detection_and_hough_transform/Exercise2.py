import numpy as np
import cv2
import matplotlib.pyplot as plt

# Auxiliar

def gauss(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    g = (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-(x**2) / (2 * sigma**2))

    g_norm = g / np.sum(g)

    return g_norm

def gaussdx(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    term1 = -1 / (np.sqrt(2 * np.pi) * sigma**3)
    term2 = x * np.exp(-(x**2) / (2 * sigma**2))

    g = term1 * term2

    g_norm = g / np.sum(np.abs(g))

    return g_norm

def aux_conv(I, k):
    k_flip = np.flip(k)
    return cv2.filter2D(I, -1, k_flip)

def image_der(I, sigma):
    G = gauss(sigma)
    D = gaussdx(sigma)

    G = np.expand_dims(G, axis=0)
    D = np.expand_dims(D, axis=0)

    I_x = aux_conv(aux_conv(I, G.T), D)

    I_y = aux_conv(aux_conv(I, G), D.T)

    return I_x, I_y

def gradient_mag(I, sigma):
    I_x, I_y = image_der(I, sigma)

    m = np.sqrt(I_x**2 + I_y**2)
    angle = np.arctan2(I_y, I_x)

    return m, angle


#######################################################################################
#######################################################################################


# Apartado a

def findedges(I, sigma, theta):
    m, angle = gradient_mag(I, sigma)

    I_e = np.zeros(m.shape)

    I_e[m >= theta] = m[m >= theta]

    return I_e

I = cv2.imread('assignment3_material/images/museum.jpg', cv2.IMREAD_GRAYSCALE)

I = I.astype(np.float64) / 255

sigma = 2
thetas = [0.05, 0.1, 0.15, 0.2]

for i in range(len(thetas)):
    t = thetas[i]
    I_edge = findedges(I, sigma, t)

    plt.subplot(2, 2, i + 1)
    plt.imshow(I_edge, cmap='gray')
    plt.title('theta = ' + str(t))
    plt.axis('off')

plt.tight_layout()
plt.show()

# question
print("Can you set the parameter so that all the edges in the image are clearly visible?")
print("No, is imposible because if you put a theta too small there will be noise as well")
print()

#######################################################################################
#######################################################################################

# Apartado b

def non_maxima_suppression(m, angle):
    row, col = m.shape
    I_nms = np.zeros((row, col))

    angle_bin = np.mod(np.floor((angle + np.pi/8) / (np.pi/4)), 4).astype(int)

    # desplazamientos dependiendo del angulo que haya salido
    dr = [0, 1, 1, 1]
    dc = [1, 1, 0, -1]

    for i in range(1, row - 1):
        for j in range(1, col - 1):
            d = angle_bin[i, j]

            n1 = m[i + dr[d], j + dc[d]]
            n2 = m[i - dr[d], j - dc[d]]

            if m[i, j] >= n1 and m[i, j] >= n2:
                I_nms[i, j] = m[i, j]

    return I_nms

I = cv2.imread('assignment3_material/images/museum.jpg', cv2.IMREAD_GRAYSCALE)
I = I.astype(np.float64) / 255
sigma = 2

m, angle = gradient_mag(I, sigma)

I_thin = non_maxima_suppression(m, angle)

plt.subplot(1, 2, 1)
plt.imshow(m, cmap='gray')
plt.title('Magnitud Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I_thin, cmap='gray')
plt.title('Non-Maxima Suppression')
plt.axis('off')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado c

def hysteresis(I_nms, t_low, t_high):
    cand = (I_nms >= t_low).astype(np.uint8)

    strong_edge = (I_nms >= t_high)

    # label is a matrix that has the connected objects
    _, label, _, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)

    valid_label = np.unique(label[strong_edge])
    valid_label = valid_label[valid_label != 0]

    I_hyst = np.isin(label, valid_label).astype(float)

    return I_hyst

I = cv2.imread('assignment3_material/images/museum.jpg', cv2.IMREAD_GRAYSCALE)
I = I.astype(np.float64) / 255

sigma = 1
t_high = 0.16
t_low = 0.04

m, angle = gradient_mag(I, sigma)
I_thresh = np.zeros_like(m)
I_thresh[m >= t_high] = m[m >= t_high]

I_nms = non_maxima_suppression(m, angle)
I_nms_thresh = np.zeros_like(I_nms)
I_nms_thresh[I_nms >= t_high] = I_nms[I_nms >= t_high]

I_final = hysteresis(I_nms, t_low, t_high)

plt.subplot(2, 2, 1)
plt.imshow(I, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(I_thresh, cmap='gray')
plt.title(f'Thresholded (thr = {t_high})')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(I_nms_thresh, cmap='gray')
plt.title(f'Nonmax. supp. (thr = {t_high})')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(I_final, cmap='gray')
plt.title(f'Hysteresis (high = {t_high}, low = {t_low})')
plt.axis('off')

plt.tight_layout()
plt.show()