import numpy as np
import cv2
import matplotlib.pyplot as plt
from a2_utils import read_data

# Apartado b

def simple_convolution(I, k):
    N = len(k) // 2

    result = np.zeros_like(I)

    k_flipped = np.flip(k)

    for i in range(N, len(I) - N):
        signal_seg = I[i - N : i + N + 1]

        result[i] = np.sum(signal_seg * k_flipped)

    return result

I = read_data('assignment2_material/signal.txt')
k = read_data('assignment2_material/kernel.txt')

my_result = simple_convolution(I, k)

# Compare with OpenCV
I_2D = np.float32(I).reshape(1, -1)
k_2D_flipped = np.float32(np.flip(k)).reshape(1, -1)
cv2_result = cv2.filter2D(I_2D, -1, k_2D_flipped).flatten() #AI

plt.plot(I, color='blue', label='Original')
plt.plot(k, color='orange', label='Kernel')
plt.plot(my_result, color='green', label='Result')
plt.plot(cv2_result, linestyle='--', color='red', label='cv2')

plt.legend()
plt.title('Result of convolution for different implementations')
plt.show()

print("Can you recognize the shape of the kernel?")
print("Yes, it has the shape of a gaussian bell")
print()
print("What is the sum of the elements in the kernel?")
print("The sum is 1")
print()
print("How does the kernel affect the signal?")
print("As it has the shape of a gaussian bell and its sum is 1, it smooths the graphic")
print()

#######################################################################################
#######################################################################################

# Apartado c

def simple_convolution_padded(I, k):
    N = len(k) // 2

    result = np.zeros_like(I)
    k_flipped = np.flip(k) #AI

    I_padded = np.pad(I, (N, N), mode='edge') # it can be 'constant', 'edge', 'reflect'...

    for i in range(len(I)):
        signal_segment = I_padded[i : i + 2*N + 1]

        result[i] = np.sum(signal_segment * k_flipped)

    return result


result_padded = simple_convolution_padded(I, k)

plt.plot(I, color='blue', label='Original')
plt.plot(k, color='orange', label='Kernel')
plt.plot(result_padded, color='green', label='Result (Padded)')
plt.plot(cv2_result, color='red', linestyle='--', label='cv2')

plt.legend()
plt.title('Convolution witd Edge Padding')
plt.show()

#######################################################################################
#######################################################################################

# Apartado d

def gauss(sigma):
    N = int(np.ceil(3 * sigma))

    x = np.arange(-N, N+1)

    g = (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-(x**2) / (2 * sigma**2))

    g_norm = g / np.sum(g)

    return g_norm, x

sigmas = [0.5, 1, 2, 3, 4]

for s in sigmas:
    kernel, x_axis = gauss(s)

    plt.plot(x_axis, kernel, label=f'sigma = {s}')

plt.legend()
plt.show()

print("Why is normalizing the kernel important for signal processing?")
print("Because the normalization makes that all the kernels sum 1. And if you use it for an image, if its greater than 1 you will make the image brighter and if its less than 1, darker")
print()

#######################################################################################
#######################################################################################

# Apartado e

s = read_data('assignment2_material/signal.txt')

k1, _ = gauss(2)
k2 = np.array([0.1, 0.6, 0.4])


# (s * k1) * k2
res1 = simple_convolution_padded(simple_convolution_padded(s, k1), k2)

# (s * k2) * k1
res2 = simple_convolution_padded(simple_convolution_padded(s, k2), k1)

# s * (k1 * k2)
k3 = np.convolve(k1, k2, mode='full') #AI
res3 = simple_convolution_padded(s, k3)

# We use np.all because np.isclose returns an array of booleans and np.all collapses everything
res1_res2 = np.all(np.isclose(res1, res2)) #AI
res1_res3 = np.all(np.isclose(res1, res3))

print(f"(s * k1) * k2 and (s * k2) * k1 identical? {res1_res2}")
print(f"(s * k1) * k2 and s * (k1 * k2) identical? {res1_res3}")


plt.subplot(1, 4, 1)
plt.plot(s)
plt.title('s')
plt.ylim([-0.2, 5.2])

plt.subplot(1, 4, 2)
plt.plot(res1)
plt.title('(s * k1) * k2')

plt.subplot(1, 4, 3)
plt.plot(res2)
plt.title('(s * k2) * k1')

plt.subplot(1, 4, 4)
plt.plot(res3)
plt.title('s * (k1 * k2)')

plt.tight_layout()
plt.show()