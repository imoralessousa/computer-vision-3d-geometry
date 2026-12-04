import numpy as np
import cv2
from matplotlib import pyplot as plt
import glob


# Assignment2

def simple_convolution(I, k):
    N = len(k) // 2

    result = np.zeros_like(I)

    k_flipped = np.flip(k)

    for i in range(N, len(I) - N):
        signal_seg = I[i - N : i + N + 1]

        result[i] = np.sum(signal_seg * k_flipped)

    return result

def simple_convolution_padded(I, k):
    N = len(k) // 2

    result = np.zeros_like(I)
    k_flipped = np.flip(k) #AI

    I_padded = np.pad(I, (N, N), mode='edge') # it can be 'constant', 'edge', 'reflect'...

    for i in range(len(I)):
        signal_segment = I_padded[i : i + 2*N + 1]

        result[i] = np.sum(signal_segment * k_flipped)

    return result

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

def simple_median(I, w):    
    mid_w = w // 2
    result = np.zeros_like(I)
    
    I_pad = np.pad(I, (mid_w, mid_w), mode='edge')
    
    for i in range(len(I)):
        window = I_pad[i : i + w]
        
        result[i] = np.median(window)
        
    return result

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

def myhist3(image, n_bins):
    H = np.zeros((n_bins, n_bins, n_bins))
    
    rows, cols, _ = image.shape
    
    size = 256 / n_bins
    
    for i in range(rows):
        for j in range (cols):
            c1 = image[i, j, 0]
            c2 = image[i, j, 1]
            c3 = image[i, j, 2]

            b1 = int(c1/size)
            b2 = int(c2/size)
            b3 = int(c3/size)

            if b1 >= size : b1 = size-1
            if b2 >= size : b2 = size-1
            if b3 >= size : b3 = size-1

            H[b1, b2, b3] += 1

    pixels = rows*cols
    H_norm = H / pixels
    
    return H_norm

def compare_histograms(p, q, method):
    if method == 'l2':
        distance = np.sqrt(np.sum((p - q)**2))
    elif method == 'chi2':
        eps = 1e-10
        distance = 0.5 * np.sum(((p - q)**2) / (p + q + eps))    
    elif method == 'intersection':
        distance = 1.0 - np.sum(np.minimum(p, q))   
    elif method == 'hellinger':
        distance = (1.0 / np.sqrt(2.0)) * np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q))**2))
    else:
        raise ValueError(f"Unknown metric")
        
    return distance

def compute_histograms(path, n_bins):
    
    file_list = glob.glob(f"{path}/*.png") #AI
    
    histograms = []
    names = []
    
    for f in file_list:
        img = cv2.imread(f)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hist = myhist3(img, n_bins).flatten()

        histograms.append(hist)
        names.append(f.replace('\\', '/').split('/')[-1]) #AI
            
    arr = np.array(histograms)
    np.save('histograms.npy', arr) #AI
    np.save('filenames.npy', np.array(names))

def apply_weights(hist, w):
    weighted_hist = hist * w

    total = np.sum(weighted_hist)
    if total > 0:
        weighted_hist = weighted_hist / total

    return weighted_hist

#######################################################################
#######################################################################

# Assignment 3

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

def second_der(I, sigma):
    I_x, I_y = image_der(I, sigma)

    G = gauss(sigma)
    D = gaussdx(sigma)
    G = np.expand_dims(G, axis=0)
    D = np.expand_dims(D, axis=0)

    I_xx = aux_conv(aux_conv(I_x, G.T), D)
    I_yy = aux_conv(aux_conv(I_y, G), D.T)
    I_xy = aux_conv(aux_conv(I_x, G), D.T)

    return I_xx, I_yy, I_xy

def gradient_mag(I, sigma):
    I_x, I_y = image_der(I, sigma)

    m = np.sqrt(I_x**2 + I_y**2)
    angle = np.arctan2(I_y, I_x)

    return m, angle

def gradient_features(I, sigma):
    m, angle = gradient_mag(I, sigma)

    angle_norm = (angle + np.pi) / (2 * np.pi)
    angle_bin = np.floor(angle_norm * 8).astype(int)

    angle_bin[angle_bin >= 8] = 7

    row, col = I.shape
    h_step = row // 8
    w_step = col // 8

    feature_vector = []

    for i in range(8):
        for j in range(8):
            r_start = i * h_step
            r_end = (i + 1) * h_step
            c_start = j * w_step
            c_end = (j + 1) * w_step

            if i == 7: r_end = row
            if j == 7: c_end = col

            cell_m = m[r_start:r_end, c_start:c_end]
            cell_angle = angle_bin[r_start:r_end, c_start:c_end]

            cell_hist = np.zeros(8)
            for b in range(8):
                cell_hist[b] = np.sum(cell_m[cell_angle == b])

            feature_vector.append(cell_hist)

    final_feature = np.array(feature_vector).flatten()

    total = np.sum(final_feature)
    if total > 0:
        final_feature = final_feature / total

    return final_feature

def findedges(I, sigma, theta):
    m, angle = gradient_mag(I, sigma)

    I_e = np.zeros(m.shape)

    I_e[m >= theta] = m[m >= theta]

    return I_e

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

def hysteresis(I_nms, t_low, t_high):
    cand = (I_nms >= t_low).astype(np.uint8)

    strong_edge = (I_nms >= t_high)

    # label is a matrix that has the connected objects
    _, label, _, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)

    valid_label = np.unique(label[strong_edge])
    valid_label = valid_label[valid_label != 0]

    I_hyst = np.isin(label, valid_label).astype(float)

    return I_hyst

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

def draw_line(rho, theta, h, w, clr='r', linewidth=0.5):
	"""
	Example usage:

	plt.imshow(I)
	draw_line(rho1, theta1, h, w)
	draw_line(rho2, theta2, h, w)
	draw_line(rho3, theta3, h, w)
	plt.show()

	"rho" and "theta": Parameters for the line which will be drawn.
	"h", "w": Height and width of an image.
	"clr": line color
	"linewidth": line width
	"""

	c = np.cos(theta)
	s = np.sin(theta)

	xs = []
	ys = []
	if s != 0:
		y = int(rho / s)
		if 0 <= y < h:
			xs.append(0)
			ys.append(y)

		y = int((rho - w * c) / s)
		if 0 <= y < h:
			xs.append(w - 1)
			ys.append(y)
	if c != 0:
		x = int(rho / c)
		if 0 <= x < w:
			xs.append(x)
			ys.append(0)

		x = int((rho - h * s) / c)
		if 0 <= x < w:
			xs.append(x)
			ys.append(h - 1)

	plt.plot(xs[:2], ys[:2], clr, linewidth=linewidth)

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

#######################################################################
#######################################################################

# Assignment 4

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

    kernel = np.ones((k_size, k_size), dtype=np.float64)
    local_max = cv2.dilate(det_norm, kernel)

    mask = (det_norm == local_max) & (det_norm > thresh)
    y_pts, x_pts = np.where(mask)

    return det_H, x_pts, y_pts

def plot_hessian_points(I_rgb, x_pts, y_pts, title=''):
    plt.imshow(I_rgb)
    plt.plot(x_pts, y_pts, 'yo', markersize=1.5)
    plt.title(title)
    plt.axis('off')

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

    kernel = np.ones((k_size, k_size), dtype=np.float64)
    local_max = cv2.dilate(R_norm, kernel)

    mask = (R_norm == local_max) & (R_norm > thresh)
    y_pts, x_pts = np.where(mask)

    return R, x_pts, y_pts

def find_correspondences(desc1, desc2):
    matches = []
    for i in range(len(desc1)):
        best_dist = np.inf
        best_j = -1
        for j in range(len(desc2)):
            dist = compare_histograms(desc1[i], desc2[j], 'hellinger')
            if dist < best_dist:
                best_dist = dist
                best_j = j
        matches.append([i, best_j])
    return matches