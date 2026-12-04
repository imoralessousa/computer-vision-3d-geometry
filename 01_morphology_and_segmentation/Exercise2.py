import numpy as np
import cv2
from matplotlib import pyplot as plt

I = cv2.imread('assignment1_material/bird.jpg')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB) # opencv uses BGR channel

I_gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

I_gray_norm = I_gray.astype(np.float64) / 255.0

# Apartado a

threshold = 0.3
mask1 = np.copy(I_gray_norm)
mask1[mask1 < threshold] = 0
mask1[mask1 >= threshold] = 1

mask2 = np.where(I_gray_norm >= threshold, 1, 0)

plt.subplot(1, 3, 1)
plt.imshow(I_gray_norm, cmap='gray')
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(mask1, cmap='gray')
plt.title("Mask1")

plt.subplot(1, 3, 3)
plt.imshow(mask2, cmap='gray')
plt.title("Mask2")

plt.show()

#######################################################################################
#######################################################################################

# Apartado b
def myhist(I, n_bins):
    # We convert the 2D image into a 1D vector
    I_flat = I.reshape(-1)
    
    H = np.zeros(n_bins)
    
    # We calculate the size of each interval
    step = 1.0 / n_bins
    
    for i in range(n_bins):
        lower = i * step
        upper = (i + 1) * step
        
        if i == n_bins - 1:
            H[i] = np.sum((I_flat >= lower) & (I_flat <= upper))
        else:
            H[i] = np.sum((I_flat >= lower) & (I_flat < upper))
            
    return H


# We calculate histograms with different bins numbers
bins_opciones = [10, 50, 255]

for idx, b in enumerate(bins_opciones):
    histograma = myhist(I_gray_norm, b)
    
    plt.subplot(1, 3, idx + 1)
    
    x_axis = np.linspace(0, 1, b)
    plt.bar(x_axis, histograma, width=(1.0/b)*0.8, color='gray')
    plt.title(f"Histogram ({b} bins)")
    plt.xlabel("Light intensity")
    plt.ylabel("Pixel amount")

plt.tight_layout()
plt.show()

# Question
print("The histograms are usually normalized by dividing the result by the sum of all cells. Why is that?")
print("To convert it to a probability distribution ")

#######################################################################################
#######################################################################################

# Apartado c

fotos = [
    'assignment1_material/Foto_normal.jpeg',
    'assignment1_material/Foto_clara.jpeg',
    'assignment1_material/Foto_oscura.jpeg'
]

titles = ["Normal", "Light", "Dark"]


bins = [10, 50, 255]

for idx, ruta in enumerate(fotos):
    I_color_foto = cv2.imread(ruta)
        
    I_gray_foto = cv2.cvtColor(I_color_foto, cv2.COLOR_BGR2GRAY)
    I_gray_norm_foto = I_gray_foto.astype(np.float64) / 255.0
    
    columnas_totales = len(bins) + 1
    plt.subplot(3, columnas_totales, idx * columnas_totales + 1)
    
    plt.imshow(I_gray_norm_foto, cmap='gray', vmin=0, vmax=1)
    plt.title(f"Photo: {titles[idx]}")
    plt.axis('off')
    
    for j, b in enumerate(bins):
        hist = myhist(I_gray_norm_foto, b)
        
        plt.subplot(3, columnas_totales, idx * columnas_totales + j + 2)
        x_axis = np.linspace(0, 1, b)
        plt.bar(x_axis, hist, width=(1.0/b)*0.8, color='gray')
        plt.title(f"Histogram ({b} bins)")
        plt.xlim([0, 1])

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado d
def otsu(I):
    bins = 256
    # 1. Calculamos el histograma y lo normalizamos (probabilidades)
    hist = myhist(I, bins)
    hist_norm = hist / np.sum(hist) 
    
    max_varianza = 0
    umbral_optimo = 0
    intensidades = np.arange(bins)
    
    # 2. Probamos todos los umbrales posibles (0 a 255)
    for t in range(bins):
        # w0 y w1 son las probabilidades de que un píxel sea fondo (0) u objeto (1)
        w0 = np.sum(hist_norm[:t])
        w1 = np.sum(hist_norm[t:])
        
        if w0 == 0 or w1 == 0:
            continue
            
        # mu0 y mu1 son los valores medios de intensidad de cada clase
        mu0 = np.sum(intensidades[:t] * hist_norm[:t]) / w0
        mu1 = np.sum(intensidades[t:] * hist_norm[t:]) / w1
        
        # Calculamos la varianza inter-clase
        varianza = w0 * w1 * (mu0 - mu1)**2
        
        # Guardamos el umbral que maximice esta varianza
        if varianza > max_varianza:
            max_varianza = varianza
            umbral_optimo = t
            
    # Devolvemos el umbral escalado al rango [0, 1]
    return umbral_optimo / (bins - 1)

# Calculamos y aplicamos el umbral de Otsu a la imagen original normalizada
umbral_otsu = otsu(I_gray_norm)
print(f"El umbral calculado por Otsu es: {umbral_otsu:.3f}")

mascara_otsu = np.where(I_gray_norm >= umbral_otsu, 1, 0)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(I_gray_norm, cmap='gray')
plt.title("Original image")

plt.subplot(1, 2, 2)
plt.imshow(mascara_otsu, cmap='gray')
plt.title(f"Otsu mask (Threshold: {umbral_otsu:.2f})")
plt.show()