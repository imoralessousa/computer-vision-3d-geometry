import numpy as np
import cv2
import matplotlib.pyplot as plt
from a3_utils import draw_line

# Apartado a

width, height = 100, 100
diag = np.sqrt(width**2 + height**2)

bins_theta = 300
bins_rho = 300

thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos = np.linspace(-diag, diag, bins_rho)

acc = np.zeros((bins_rho, bins_theta))

x, y = 50, 90

for j in range(bins_theta):
    theta = thetas[j]

    rho = x * np.cos(theta) + y * np.sin(theta)

    i = np.argmin(np.abs(rhos - rho))

    acc[i, j] += 1

plt.subplot(1, 2, 1)
I = np.zeros((height, width))
plt.imshow(I, cmap='gray')

for i in range(bins_rho):
    for j in range(bins_theta):
        if acc[i, j] > 0:
            rho_real = rhos[i]
            theta_real = thetas[j]
            draw_line(rho_real, theta_real, height, width, clr='g')

plt.plot(x, y, 'y*', markersize=10)
plt.title('Image space')
plt.xlim(0, width)
plt.ylim(height, 0) 

plt.subplot(1, 2, 2)
plt.imshow(acc, cmap='gray', extent=[-np.pi/2, np.pi/2, diag, -diag], aspect='auto')
plt.title('Hough parameter space')
plt.xlabel('Theta (radianes)')
plt.ylabel('Rho (píxeles)')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado b

# Carga la matriz acumuladora
def hough_find_lines(I_bin, bins_theta, bins_rho, threshold):
    height, width = I_bin.shape
    diag = np.sqrt(height**2 + width**2)
    thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
    rhos = np.linspace(-diag, diag, bins_rho)
    acc = np.zeros((bins_rho, bins_theta))

    y_coord, x_coord = np.nonzero(I_bin) # Coge cada pixel no cero

    for k in range(len(x_coord)):
        x, y = x_coord[k], y_coord[k]
        for j in range(bins_theta):
            theta = thetas[j]

            rho = x * np.cos(theta) + y * np.sin(theta)

            i = np.argmin(np.abs(rhos - rho))

            acc[i, j] += 1

    return acc

bins_theta = 200
bins_rho = 200
thresh = 0

I_synth = np.zeros((100, 100))
I_synth[10, 10] = 1
I_synth[10, 20] = 1 
A_synth = hough_find_lines(I_synth, bins_theta, bins_rho, thresh)

plt.subplot(1, 3, 1)
plt.imshow(A_synth, aspect='auto')
plt.title('synthetic')

I_oneline = cv2.imread('assignment3_material/images/oneline.png', cv2.IMREAD_GRAYSCALE)
edges = cv2.Canny(I_oneline, 100, 200)
A_oneline = hough_find_lines(edges, bins_theta, bins_rho, thresh)

plt.subplot(1, 3, 2)
plt.imshow(A_oneline, aspect='auto')
plt.title('oneline.png')

I_rect = cv2.imread('assignment3_material/images/rectangle.png', cv2.IMREAD_GRAYSCALE)
edges_rect = cv2.Canny(I_rect, 100, 200)
A_rect = hough_find_lines(edges_rect, bins_theta, bins_rho, thresh)

plt.subplot(1, 3, 3)
plt.imshow(A_rect, aspect='auto')
plt.title('rectangle.png')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado c

def nonmaxima_suppression_box(acc, k):
    row, col = acc.shape
    out = np.zeros_like(acc)

    half = k // 2

    y_coord, x_coord = np.nonzero(acc)

    for i in range(len(y_coord)):
        y = y_coord[i]
        x = x_coord[i]
        
        val = acc[y, x]
        
        y_min = max(0, y - half)
        y_max = min(row, y + half + 1)
        x_min = max(0, x - half)
        x_max = min(col, x + half + 1)
        
        window = acc[y_min:y_max, x_min:x_max]
        
        if val == np.max(window):
            max_idx = np.argmax(window)
            local_y, local_x = np.unravel_index(max_idx, window.shape)
            
            global_max_y = y_min + local_y
            global_max_x = x_min + local_x
            
            if y == global_max_y and x == global_max_x:
                out[y, x] = val
                
    return out

#######################################################################################
#######################################################################################

# Apartado d

def draw_lines(I, acc, thetas, rhos, threshold):
    y, x = np.where(acc > threshold)

    if len(I.shape) == 2:
        I_color = cv2.cvtColor((I * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    else:
        I_color = I.copy()

    plt.imshow(I_color)

    height, width = I.shape[:2]
    for k in range(len(y)):
        rho = rhos[y[k]]
        theta = thetas[x[k]]

        draw_line(rho, theta, height, width, clr='r')

bins_theta = 300
bins_rho = 300
k_size = 3


I_synth = np.zeros((100, 100))
I_synth[10, 10] = 1
I_synth[10, 20] = 1
diag_synth = np.sqrt(100**2 + 100**2)
thetas_synth = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos_synth = np.linspace(-diag_synth, diag_synth, bins_rho)

A_synth = hough_find_lines(I_synth, bins_theta, bins_rho, threshold=0)
A_synth_nms = nonmaxima_suppression_box(A_synth, k_size)

plt.subplot(1, 3, 1)
plt.title('synthetic')
draw_lines(I_synth, A_synth_nms, thetas_synth, rhos_synth, threshold=1)

####

I_oneline = cv2.imread('assignment3_material/images/oneline.png')
I_oneline_color = cv2.cvtColor(I_oneline, cv2.COLOR_BGR2RGB)
I_oneline_gray = cv2.cvtColor(I_oneline, cv2.COLOR_BGR2GRAY)

edges = cv2.Canny(I_oneline, 100, 200)

height, width = I_oneline_gray.shape
diag_one = np.sqrt(height**2 + width**2)
thetas_one = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos_one = np.linspace(-diag_one, diag_one, bins_rho)

A_one = hough_find_lines(edges, bins_theta, bins_rho, threshold=0)
A_one_nms = nonmaxima_suppression_box(A_one, k_size)

plt.subplot(1, 3, 2)
plt.title('oneline.png')
draw_lines(I_oneline_color, A_one_nms, thetas_one, rhos_one, threshold=100)

####

I_rect = cv2.imread('assignment3_material/images/rectangle.png')
I_rect_color = cv2.cvtColor(I_rect, cv2.COLOR_BGR2RGB)
I_rect_gray = cv2.cvtColor(I_rect, cv2.COLOR_BGR2GRAY)
edges_rect = cv2.Canny(I_rect, 100, 200)

height, width = I_rect_gray.shape
diag_rect = np.sqrt(height**2 + width**2)
thetas_rect = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos_rect = np.linspace(-diag_rect, diag_rect, bins_rho)

A_rect = hough_find_lines(edges_rect, bins_theta, bins_rho, threshold=0)
A_rect_nms = nonmaxima_suppression_box(A_rect, k_size)

plt.subplot(1, 3, 3)
plt.title('rectangle.png')
draw_lines(I_rect_color, A_rect_nms, thetas_rect, rhos_rect, threshold=80)

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado e
def extract_top_n_lines(I, acc, thetas, rhos, n=10):
    idx_ord = np.argsort(acc.ravel()) #IA era muy sencillo pero no se me ocurria
    flat_idx = idx_ord[::-1][:n]

    y, x = np.unravel_index(flat_idx, acc.shape)

    if len(I.shape) == 2:
        I_color = cv2.cvtColor((I * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    else:
        I_color = I.copy()

    plt.imshow(I_color)

    height, width = I.shape[:2]
    for k in range(n):
        rho = rhos[y[k]]
        theta = thetas[x[k]]
        draw_line(rho, theta, height, width, clr='r')

bins_theta = 300
bins_rho = 300
k_size = 10
top_n = 10

images = ['bricks.jpg', 'pier.jpg']

for i, name in enumerate(images):
    I = cv2.imread(f'assignment3_material/images/{name}')
    I_color = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)
    I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
            
    I_blurred = cv2.GaussianBlur(I_gray, (5, 5), 1.5)
    edges = cv2.Canny(I_blurred, 50, 150)
    
    height, width = I_gray.shape
    diag = np.sqrt(height**2 + width**2)
    thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
    rhos = np.linspace(-diag, diag, bins_rho)
    
    acc = hough_find_lines(edges, bins_theta, bins_rho, threshold=0)
    acc_nms = nonmaxima_suppression_box(acc, k_size)
    

    plt.subplot(2, 2, i + 1)
    plt.imshow(acc, aspect='auto')
    plt.title(f'{name} (Accumulator)')
    
    plt.subplot(2, 2, i + 3)
    extract_top_n_lines(I_color, acc_nms, thetas, rhos, n=top_n)

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado f

def hough_find_lines_orientation(I_bin, edge_angles, bins_theta, bins_rho, threshold):
    height, width = I_bin.shape
    diag = np.sqrt(height**2 + width**2)

    thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
    rhos = np.linspace(-diag, diag, bins_rho)

    A = np.zeros((bins_rho, bins_theta))
    y_coord, x_coord = np.nonzero(I_bin)

    tolerance = 5 * np.pi / 180

    for k in range(len(x_coord)):
        x = x_coord[k]
        y = y_coord[k]

        angle = edge_angles[y, x]
        edge_theta = angle

        while edge_theta > np.pi / 2.0:
            edge_theta -= np.pi
        while edge_theta < -np.pi / 2.0:
            edge_theta += np.pi
            
        for j in range(bins_theta):
            theta = thetas[j]
            dist = abs(theta - edge_theta)

            # Si la distancia es > 90º
            if dist > np.pi / 2.0:
                dist = np.pi - dist
                
            if dist <= tolerance:
                rho = x * np.cos(theta) + y * np.sin(theta)
                i = np.argmin(np.abs(rhos - rho))                
                A[i, j] += 1
                
    return A

I_rect = cv2.imread('assignment3_material/images/rectangle.png', cv2.IMREAD_GRAYSCALE)
I_rect_norm = I_rect / 255.0

edges = cv2.Canny(I_rect, 100, 200)

grad_x = np.zeros_like(I_rect_norm)
grad_x[:, :-1] = I_rect_norm[:, 1:] - I_rect_norm[:, :-1]

grad_y = np.zeros_like(I_rect_norm)
grad_y[:-1, :] = I_rect_norm[1:, :] - I_rect_norm[:-1, :]

angles_matrix = np.arctan2(grad_y, grad_x)

bins_theta = 300
bins_rho = 300
height, width = I_rect.shape
diag = np.sqrt(height**2 + width**2)
thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos = np.linspace(-diag, diag, bins_rho)


acc_original = hough_find_lines(edges, bins_theta, bins_rho, 0) 
acc_oriented = hough_find_lines_orientation(edges, angles_matrix, bins_theta, bins_rho, 0)

A_normal_nms = nonmaxima_suppression_box(acc_original, k=15)
A_oriented_nms = nonmaxima_suppression_box(acc_oriented, k=15)


plt.subplot(2, 2, 1)
plt.imshow(acc_original, aspect='auto')
plt.title('normal')

plt.subplot(2, 2, 2)
plt.imshow(acc_oriented, aspect='auto')
plt.title('orientation')

plt.subplot(2, 2, 3)
draw_lines(I_rect_norm, A_normal_nms, thetas, rhos, threshold=80)
plt.title('Detected lines (normal)')

plt.subplot(2, 2, 4)
draw_lines(I_rect_norm, A_oriented_nms, thetas, rhos, threshold=80)
plt.title('Detected lines (orientation)')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado g

def hough_normalize_accumulator(acc, thetas, rhos, height, width):
    acc_norm = np.zeros_like(acc, dtype=np.float32)
    bins_rho, bins_theta = acc.shape
    
    for j in range(bins_theta):
        theta = thetas[j]
        x = np.cos(theta)
        y = np.sin(theta)

        # La idea no es mia
        for i in range(bins_rho):
            votes = acc[i, j]
            
            if votes > 0:
                rho = rhos[i]
                
                intersec_x = []
                intersec_y = []
                
                # Borde izq
                if y != 0:
                    y_val = rho / y
                    if 0 <= y_val <= height - 1:
                        intersec_x.append(0)
                        intersec_y.append(y_val)
                        
                # Borde der
                if y != 0:
                    y_val = (rho - (width - 1) * x) / y
                    if 0 <= y_val <= height - 1:
                        intersec_x.append(width - 1)
                        intersec_y.append(y_val)
                        
                # Borde sup
                if x != 0:
                    x_val = rho / x
                    if 0 <= x_val <= width - 1:
                        intersec_x.append(x_val)
                        intersec_y.append(0)
                        
                # Borde inf
                if x != 0:
                    x_val = (rho - (height - 1) * y) / x
                    if 0 <= x_val <= width - 1:
                        intersec_x.append(x_val)
                        intersec_y.append(height - 1)
                        
                if len(intersec_x) >= 2:
                    x1 = intersec_x[0]
                    y1 = intersec_y[0]
                    x2 = intersec_x[1]
                    y2 = intersec_y[1]
                    
                    length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                    
                    if length > 0:
                        acc_norm[i, j] = votes / length
                    else:
                        acc_norm[i, j] = 0
                else:
                    acc_norm[i, j] = 0
            else:
                acc_norm[i, j] = 0
                
    return acc_norm

I_rect = cv2.imread('assignment3_material/images/rectangle.png', cv2.IMREAD_GRAYSCALE)
I_rect_norm = I_rect / 255.0
edges_rect = cv2.Canny(I_rect, 100, 200)

bins_theta = 300
bins_rho = 300
height, width = I_rect.shape
diag = np.sqrt(height**2 + width**2)
thetas = np.linspace(-np.pi/2, np.pi/2, bins_theta)
rhos = np.linspace(-diag, diag, bins_rho)

acc = hough_find_lines(edges_rect, bins_theta, bins_rho, threshold=0)
acc_nms = nonmaxima_suppression_box(acc, k=15)

acc_norm = hough_normalize_accumulator(acc, thetas, rhos, height, width)
acc_norm_nms = nonmaxima_suppression_box(acc_norm, k=15)


plt.subplot(2, 2, 1)
plt.imshow(acc, aspect='auto')
plt.title('Acumulador Estándar')

plt.subplot(2, 2, 2)
plt.imshow(acc_norm, aspect='auto')
plt.title('Acumulador Normalizado')

plt.subplot(2, 2, 3)
draw_lines(I_rect_norm, acc_nms, thetas, rhos, threshold=80)
plt.title('Rectángulo (Estándar)')

plt.subplot(2, 2, 4)
draw_lines(I_rect_norm, acc_norm_nms, thetas, rhos, threshold=0.3)
plt.title('Rectángulo (Normalizado)')

plt.tight_layout()
plt.show()

print("Voto máximo estándar:", np.max(acc))
print("Voto máximo normalizado:", np.max(acc_norm))

#######################################################################################
#######################################################################################

# Apartado h

def hough_find_circles(I_bin, radius):
    height, width = I_bin.shape
    acc = np.zeros((height, width), dtype=np.float32)
    y_coords, x_coords = np.nonzero(I_bin)
    angles = 360
    thetas = np.linspace(0, 2 * np.pi, angles)
    
    cos_thetas = np.cos(thetas)
    sin_thetas = np.sin(thetas)
    
    for k in range(len(x_coords)):
        x = x_coords[k]
        y = y_coords[k]
        
        for j in range(angles):
            # Ecuación paramétrica para encontrar el centro
            a = int(round(x - radius * cos_thetas[j]))
            b = int(round(y - radius * sin_thetas[j]))
            
            if 0 <= a < width and 0 <= b < height:
                acc[b, a] += 1
    return acc


I_eclipse = cv2.imread('assignment3_material/images/eclipse.jpg')
I_eclipse_color = cv2.cvtColor(I_eclipse, cv2.COLOR_BGR2RGB)
I_eclipse_gray = cv2.cvtColor(I_eclipse, cv2.COLOR_BGR2GRAY)

edges_eclipse = cv2.Canny(I_eclipse_gray, 100, 200)

fixed_radius = 47
A_circles = hough_find_circles(edges_eclipse, fixed_radius)
A_circles_nms = nonmaxima_suppression_box(A_circles, k=40)


plt.subplot(1, 2, 1)
plt.imshow(A_circles, aspect='auto')
plt.title('Acumulador de Círculos')

plt.subplot(1, 2, 2)
plt.imshow(I_eclipse_color)

y_centers, x_centers = np.where(A_circles_nms > 45)

for i in range(len(y_centers)):
    c_x = x_centers[i]
    c_y = y_centers[i]
    
    circle = plt.Circle((c_x, c_y), fixed_radius, color='g', fill=False) #IA
    plt.gca().add_patch(circle) #IA
    
plt.title('Detected circles (eclipse.jpg)')
plt.tight_layout()
plt.show()
    