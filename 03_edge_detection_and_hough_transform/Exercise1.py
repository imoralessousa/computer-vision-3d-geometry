import numpy as np
import cv2
import matplotlib.pyplot as plt
import glob

# Apartado b

def gaussdx(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    term1 = -1 / (np.sqrt(2 * np.pi) * sigma**3)
    term2 = x * np.exp(-(x**2) / (2 * sigma**2))

    g = term1 * term2

    g_norm = g / np.sum(np.abs(g))

    return g_norm


#######################################################################################
#######################################################################################

# Apartado c

def gauss(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    g = (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-(x**2) / (2 * sigma**2))

    g_norm = g / np.sum(g)

    return g_norm

impulse = np.zeros((50, 50))
impulse[25, 25] = 1

sigma = 5
G = gauss(sigma)
D = gaussdx(sigma)

G = np.expand_dims(G, axis=0)
D = np.expand_dims(D, axis=0)

def aux_conv(I, k):
    k_flip = np.flip(k)
    return cv2.filter2D(I, -1, k_flip)

G_GT = aux_conv(aux_conv(impulse, G), G.T)
G_DT = aux_conv(aux_conv(impulse, G), D.T)
D_GT = aux_conv(aux_conv(impulse, D), G.T)
GT_D = aux_conv(aux_conv(impulse, G.T), D)
DT_G = aux_conv(aux_conv(impulse, D.T), G)

plt.subplot(2, 3, 1)
plt.imshow(impulse, cmap='gray')
plt.title('I (Impulse)')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(G_DT, cmap='gray')
plt.title('(I * G) * D^T')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(D_GT, cmap='gray')
plt.title('(I * D) * G^T')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(G_GT, cmap='gray')
plt.title('(I * G) * G^T')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(GT_D, cmap='gray')
plt.title('(I * G^T) * D')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(DT_G, cmap='gray')
plt.title('(I * D^T) * G')
plt.axis('off')

plt.tight_layout()
plt.show()

# Hacer el cálculo con dos kernels de 1D reducen el cálculo de O(K**2) a O(2K) operaciones por pixel

#######################################################################################
#######################################################################################

# Apartado d

def image_der(I, sigma):
    G = gauss(sigma)
    D = gaussdx(sigma)

    G = np.expand_dims(G, axis=0)
    D = np.expand_dims(D, axis=0)

    I_x = aux_conv(aux_conv(I, G.T), D) # Suaviza en vertical (G.T) y deriva en horizontal (D)

    I_y = aux_conv(aux_conv(I, G), D.T) # Suaviza en horizontal (G) y deriva en vertical (D.T)

    return I_x, I_y

def second_der(I, sigma):
    I_x, I_y = image_der(I, sigma)

    G = gauss(sigma)
    D = gaussdx(sigma)
    G = np.expand_dims(G, axis=0)
    D = np.expand_dims(D, axis=0)

    I_xx = aux_conv(aux_conv(I_x, G.T), D)
    I_yy = aux_conv(aux_conv(I_y, G), D.T)
    I_xy = aux_conv(aux_conv(I_x, G), D.T) # Habría sido lo mismo hacerlo con G.T y después D

    return I_xx, I_yy, I_xy

def gradient_mag(I, sigma):
    I_x, I_y = image_der(I, sigma)

    m = np.sqrt(I_x**2 + I_y**2)
    angle = np.arctan2(I_y, I_x)

    return m, angle

I = cv2.imread('assignment3_material/images/museum.jpg', cv2.IMREAD_GRAYSCALE)
I = I.astype(np.float64) / 255.0

sigma = 2
I_x, I_y = image_der(I, sigma)
m, angle = gradient_mag(I, sigma)

# Transform the angle (-pi to pi) to Hue (0 to 179)
H = ((angle + np.pi) / (2 * np.pi)) * 179

# Max saturation
S = np.ones_like(H) * 255

m_norm = (m / np.max(m)) * 255
V = m_norm

HSV = np.zeros((I.shape[0], I.shape[1], 3), dtype=np.uint8)
HSV[:, :, 0] = H.astype(np.uint8)
HSV[:, :, 1] = S.astype(np.uint8)
HSV[:, :, 2] = V.astype(np.uint8)

Idir_rgb = cv2.cvtColor(HSV, cv2.COLOR_HSV2RGB)

plt.subplot(2, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('I')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(I_x, cmap='gray')
plt.title('Ix')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(I_y, cmap='gray')
plt.title('Iy')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(m, cmap='gray')
plt.title('Imag')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(angle, cmap='gray')
plt.title('Idir')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(Idir_rgb)
plt.title('Idir (HSV)')
plt.axis('off')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado e

def gradient_features(I, sigma):
    m, angle = gradient_mag(I, sigma)

    angle_norm = (angle + np.pi) / (2 * np.pi)
    angle_bin = np.floor(angle_norm * 8).astype(int)

    angle_bin[angle_bin >= 8] = 7

    r, c = I.shape
    h_step = r // 8
    w_step = c // 8

    feature_vec = []

    for i in range(8):
        for j in range(8):
            r_start = i * h_step
            r_end = (i + 1) * h_step
            c_start = j * w_step
            c_end = (j + 1) * w_step

            if i == 7: r_end = r
            if j == 7: c_end = c

            cell_m = m[r_start:r_end, c_start:c_end]
            cell_angle = angle_bin[r_start:r_end, c_start:c_end]

            cell_hist = np.zeros(8)
            for b in range(8):
                cell_hist[b] = np.sum(cell_m[cell_angle == b])

            feature_vec.append(cell_hist)

            # Se suma la magnitud cell_m en cada bin en lugar de contar cuantos pixeles tiene ese angulo porque en las zonas homogeneas (fondo) el gradiente tiene angulos aleatorios por el ruido del sensor pero su magnitud es casi 0. Esto garantiza escoger los bordes reales

    final_feature = np.array(feature_vec).flatten()

    total = np.sum(final_feature)
    if total > 0:
        final_feature = final_feature / total
        # Al normalizar por el total el descriptor se vuelve invariante a cambios de contraste/iluminacion

    return final_feature

path = '../assignment2/assignment2_material/dataset'
file_list = glob.glob(f"{path}/*.png")

histograms = []
names = []
sigma = 1.5

for f in file_list:
    img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = img.astype(np.float64) / 255.0
        hist = gradient_features(img, sigma)

        histograms.append(hist)
        names.append(f.replace('\\', '/').split('/')[-1])

ref_img = 'object_05_4.png'
ref_index = names.index(ref_img)
ref_hist = histograms[ref_index]

distances = []
for i in range(len(histograms)):
    dist = np.sqrt(np.sum((ref_hist - histograms[i])**2))
    distances.append((dist, names[i], histograms[i]))

distances.sort()
best = distances[:6]

for i in range(6):
    dist_val, img_name, img_hist = best[i]
    
    plt.subplot(2, 6, i + 1)
    I_color = cv2.imread(f"{path}/{img_name}")
    I_color = cv2.cvtColor(I_color, cv2.COLOR_BGR2RGB)
    plt.imshow(I_color)
    
    dist_corta = round(dist_val, 3)
    plt.title(img_name + "\nL2: " + str(dist_corta))
    plt.axis('off')
    
    plt.subplot(2, 6, i + 7)
    plt.bar(np.arange(len(img_hist)), img_hist, width=1)
    
plt.tight_layout()
plt.show()
    