import numpy as np
import cv2
import matplotlib.pyplot as plt
from a2_utils import gauss_noise, sp_noise

# aux

def simple_convolution_padded(I, k):
    N = len(k) // 2

    result = np.zeros_like(I)
    k_flipped = np.flip(k)

    I_padded = np.pad(I, (N, N), mode='edge') # it can be 'constant', 'edge', 'reflect'...

    for i in range(len(I)):
        signal_segment = I_padded[i : i + 2*N + 1]

        result[i] = np.sum(signal_segment * k_flipped)

    return result

# Apartado a

print("What kinds of kernels can be used in this way and what are their properties?")
print("We can use the 2D kernels that we can express as the product of 2 1D kernels (separables)")
print("Its propertie is that is easier and more efficient to separate your 2D kernel into 2 1D kernels to make any calculus")
print()

def gauss(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    g = (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-(x**2) / (2 * sigma**2))

    g_norm = g / np.sum(g)

    return g_norm

def gaussfilter(I, sigma):
    g = gauss(sigma)

    row = np.expand_dims(g, axis=0)

    I_x = cv2.filter2D(I, -1, row)
    I_xy = cv2.filter2D(I_x, -1, row.T)

    return I_xy

I = cv2.imread('assignment2_material/images/cameraman.jpg')
I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
I_gray = I_gray.astype(np.float64) / 255


I_gauss_noise = gauss_noise(I_gray)
I_sp_noise = sp_noise(I_gray)

sigma = 1.5
I_gauss = gaussfilter(I_gauss_noise, sigma)
I_sp = gaussfilter(I_sp_noise, sigma)


plt.subplot(2, 3, 1)
plt.imshow(I_gray, cmap='gray', vmin=0, vmax=1) #AI
plt.title('Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(I_gauss_noise, cmap='gray', vmin=0, vmax=1)
plt.title('Gaussian Noise')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(I_gauss, cmap='gray', vmin=0, vmax=1)
plt.title(f'Filtered (Gaussian Noise, sigma={sigma})')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(I_sp_noise, cmap='gray', vmin=0, vmax=1)
plt.title('Salt & Pepper')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(I_sp, cmap='gray', vmin=0, vmax=1)
plt.title(f'Filtered (S&P Noise, sigma={sigma})')
plt.axis('off')

plt.tight_layout()
plt.show()

print("Which noise is better removed using the Gaussian filter and why?")
print("It removes better Gaussian noise because it makes an average between the neighbours. Gaussian noise adds or substract small random values so we you make the average those values tends to contrarest themselves")
print()

#######################################################################################
#######################################################################################

# Apartado b

I = cv2.imread('assignment2_material/images/fox.jpg')
I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
I_gray = I_gray.astype(np.float64) / 255.0

k = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=np.float64)

I_sharp = cv2.filter2D(I_gray, -1, k)

I_sharp = np.clip(I_sharp, 0, 1) # Makes every value between 0 and 1 - AI

plt.subplot(1, 2, 1)
plt.imshow(I_gray, cmap='gray', vmin=0, vmax=1)
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I_sharp, cmap='gray', vmin=0, vmax=1)
plt.title('Sharpened Image')
plt.axis('off')

plt.tight_layout()
plt.show()

print("On which parts of the image does the sharpening kernel have the strongest effect?")
print("Where there are borders which can see easily or where there is high contrast")
print()

#######################################################################################
#######################################################################################

# Apartado c

def simple_median(I, w):    
    mid_w = w // 2
    result = np.zeros_like(I)
    
    I_pad = np.pad(I, (mid_w, mid_w), mode='edge')
    
    for i in range(len(I)):
        window = I_pad[i : i + w]
        
        result[i] = np.median(window)
        
    return result

# AI to make the graphic similar
I_ori = np.zeros(40)
I_ori[10:20] = 1.0

I_corrupt = I_ori.copy()
I_corrupt[13] = 0.0  
I_corrupt[17] = 3.0  

k = gauss(1.5)

I_gauss = simple_convolution_padded(I_corrupt, k)

I_median = simple_median(I_corrupt, 5)


plt.subplot(1, 4, 1)
plt.plot(I_ori)
plt.title('Original')
plt.ylim([0, 3.2]) #AI

plt.subplot(1, 4, 2)
plt.plot(I_corrupt)
plt.title('Corrupted')
plt.ylim([0, 3.2])

plt.subplot(1, 4, 3)
plt.plot(I_gauss)
plt.title('Gauss')
plt.ylim([0, 3.2])

plt.subplot(1, 4, 4)
plt.plot(I_median)
plt.title('Median')
plt.ylim([0, 3.2])

plt.tight_layout()
plt.show()

print("What does the result look like and why?")
print("The Gaussian filter produces a blurry signal because it calculates an average. The median filter restores the original shape because it sorts the values and picks the middle one.")
print()
print("Which filter performs better at this specific task?")
print("The median filter performs  better because it removes salt and pepper noise without destroying the sharp edges.")
print()
print("Does the order matter in the case of the median filter?")
print("Yes. The median filter calculates values based on the current state of the array, so changing the order of multiple median filters changes the output.")
print()
print("What is the name of filters like this?")
print("Non-linears filters")
print()

#######################################################################################
#######################################################################################

# Apartado d

def simple_median_2d(I, w):
    half_w = w // 2
    result = np.zeros_like(I)
    
    I_pad = np.pad(I, ((half_w, half_w), (half_w, half_w)), mode='edge')
    
    rows, cols = I.shape
    for i in range(rows):
        for j in range(cols):
            window = I_pad[i : i + w, j : j + w]
            
            result[i, j] = np.median(window)
            
    return result

I = cv2.imread('assignment2_material/images/cameraman.jpg')
I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
I_gray = I_gray.astype(np.float64) / 255.0

I_gauss = gauss_noise(I_gray)
I_sp = sp_noise(I_gray)

w = 3
I_gauss_filter = simple_median_2d(I_gauss, w)
I_sp_filter = simple_median_2d(I_sp, w)

plt.subplot(2, 3, 1)
plt.imshow(I_gray, cmap='gray', vmin=0, vmax=1)
plt.title('Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(I_gauss, cmap='gray', vmin=0, vmax=1)
plt.title('Gaussian noise')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(I_sp, cmap='gray', vmin=0, vmax=1)
plt.title('S&P noise')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(I_gauss_filter, cmap='gray', vmin=0, vmax=1)
plt.title('Median filter Gaussian noise')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(I_sp_filter, cmap='gray', vmin=0, vmax=1)
plt.title('Median filtered S&P noise')
plt.axis('off')

plt.tight_layout()
plt.show()

print("What is the computational complexity of the Gaussian filter operation?")
print("If we have an image with size N x M and a 2D Gaussian kernel of size W x W, the complexity is O(N x M x W^2) But, if we use the separable property, the complexity is O(N x M x W)")
print()
print("How about the median filter? What does it depend on?")
print("It depends on the image dimensions N x M and the number of elements inside W x W")
print()
print("Describe the computational complexity using the O(·) notation")
print("As our W x W window has W^2 elements, sorting one window will takes W^2*log(W^2), simplifying O(W^2 x logW) per pixel as we have to do it in N x M pixels the complexity is O(N x M x W^2 x logW)")
print()
