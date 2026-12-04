import numpy as np
import cv2
import matplotlib.pyplot as plt
from auxiliar import *
from a4_utils import *
import random

print("Looking at the equation above, which parameters account for translation and which for rotation and scale?")
print("Translation - p3 and p4. Rotation and scale - p1 and p2")
print()
print("Write down a sketch of an algorithm to determine similarity transform from a set of point correspondences P = [(xr1, xt1),(xr2, xt2), . . .(xrn, xtn)]. For more details, consult the lecture notes")

# Apartado a

def estimate_homography(point1, point2):
    A = []
    for i in range(len(point1)):
        xr, yr = point1[i]
        xt, yt = point2[i]
        A.append([xr, yr, 1, 0, 0, 0, -xt * xr, -xt * yr, -xt])
        A.append([0, 0, 0, xr, yr, 1, -yt * xr, -yt * yr, -yt])

    A = np.array(A, dtype=np.float64)
    U, S, VT = np.linalg.svd(A)

    h = VT[-1, :]
    h = h / h[-1]
    H = h.reshape((3, 3))

    return H

I1 = cv2.imread('assignment4_material/data/newyork/newyork_a.jpg')
I2 = cv2.imread('assignment4_material/data/newyork/newyork_b.jpg')
I1_rgb = cv2.cvtColor(I1, cv2.COLOR_BGR2RGB)
I2_rgb = cv2.cvtColor(I2, cv2.COLOR_BGR2RGB)

data_ny = np.loadtxt('assignment4_material/data/newyork/newyork.txt')
pts1_ny = data_ny[:, :2]
pts2_ny = data_ny[:, 2:]
matches_ny = [[i, i] for i in range(len(pts1_ny))]

display_matches(I1_rgb, I2_rgb, pts1_ny, pts2_ny, matches_ny)
plt.show()

H_ny = estimate_homography(pts1_ny, pts2_ny)
H_ny_ref = np.loadtxt('assignment4_material/data/newyork/H.txt')
print('H estimada (New York):\n', H_ny)
print('H referencia (H.txt):\n', H_ny_ref)

h2, w2 = I2_rgb.shape[:2]
I1_ny_warped = cv2.warpPerspective(I1_rgb, H_ny, (w2, h2))

plt.subplot(1, 2, 1)
plt.imshow(I1_ny_warped)
plt.title('New York warped')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I2_rgb)
plt.imshow(I1_ny_warped, alpha=0.5)
plt.title('Overlay (alpha=0.5)')
plt.axis('off')

plt.tight_layout()
plt.show()


I1 = cv2.imread('assignment4_material/data/graf/graf_a.jpg')
I2 = cv2.imread('assignment4_material/data/graf/graf_b.jpg')
I1_rgb = cv2.cvtColor(I1, cv2.COLOR_BGR2RGB)
I2_rgb = cv2.cvtColor(I2, cv2.COLOR_BGR2RGB)

data_gr = np.loadtxt('assignment4_material/data/graf/graf.txt')
point1_gr = data_gr[:, :2]
point2_gr = data_gr[:, 2:]
matches_gr = [[i, i] for i in range(len(point1_gr))]

display_matches(I1_rgb, I2_rgb, point1_gr, point2_gr, matches_gr)
plt.show()

H_gr = estimate_homography(point1_gr, point2_gr)
print('H estimada (Graf):\n', H_gr)

h2, w2 = I2_rgb.shape[:2]
I1_gr_warp = cv2.warpPerspective(I1_rgb, H_gr, (w2, h2))

plt.subplot(1, 2, 1)
plt.imshow(I1_gr_warp)
plt.title('Graf warped')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I2_rgb)
plt.imshow(I1_gr_warp, alpha=0.5)
plt.title('Overlay (alpha=0.5)')
plt.axis('off')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado b

def ransac_line_fitting(k_iter=40, thresh=0.03):
    np.random.seed(2)
    random.seed(2)

    N = 50
    noise_scale = 0.1

    start = np.random.random(2)
    end = np.random.random(2)
    a, b = get_line_equation(start, end)

    points = []
    for x in np.linspace(0, 1, num=N):
        y = a * x + b
        x += (np.random.random() - 0.5) * noise_scale
        y += (np.random.random() - 0.5) * noise_scale
        if 0 < y < 1:
            points.append((x, y))

    for _ in range(15):
        points.append((np.random.random(), np.random.random()))

    best_count = 0
    best_k = 0
    best_n = 0

    plt.figure(figsize=(7, 7))

    for it in range(k_iter):
        plt.clf()

        p1, p2 = random.sample(points, 2)
        if p1[0] == p2[0]:
            continue

        k, n = get_line_equation(p1, p2)

        inliers = []
        outliers = []
        for pt in points:
            dist = abs(k * pt[0] - pt[1] + n) / np.sqrt(k ** 2 + 1)
            if dist < thresh:
                inliers.append(pt)
            else:
                outliers.append(pt)

        if len(inliers) > best_count:
            best_count = len(inliers)
            inliers_arr = np.array(inliers)
            best_k, best_n = np.polyfit(inliers_arr[:, 0], inliers_arr[:, 1], 1)

        if len(outliers) > 0:
            outliers_arr = np.array(outliers)
            plt.plot(outliers_arr[:, 0], outliers_arr[:, 1], 'ko', markersize=5, label='Outliers')
        if len(inliers) > 0:
            inliers_arr = np.array(inliers)
            plt.plot(inliers_arr[:, 0], inliers_arr[:, 1], 'bo', markersize=5, label='Inliers')

        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r*', markersize=10, label='Selected points')

        plt.axline((start[0], start[1]), (end[0], end[1]), color='k', linestyle=':', label='True line')
        plt.axline((p1[0], p1[1]), (p2[0], p2[1]), color='r', label='Current line')
        if best_count > 0:
            plt.axline((0, best_n), (1, best_k + best_n), color='g', linewidth=2, label='Best line')

        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.title(f'Iter {it + 1}/{k_iter} - Inliers: {len(inliers)} (Best: {best_count})')
        plt.legend(loc='upper right', fontsize=8)
        plt.axis('square')

        plt.draw()
        plt.pause(0.25)

    plt.show()


ransac_line_fitting()

#######################################################################################
#######################################################################################

# Apartado c

def find_matches(I1, I2, sigma=1.5, thresh=0.08, k_size=7):
    I1_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    I2_gray = cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0

    _, x1, y1 = harris_points(I1, sigma=sigma, thresh=thresh, alpha=0.06, k_size=k_size)
    _, x2, y2 = harris_points(I2, sigma=sigma, thresh=thresh, alpha=0.06, k_size=k_size)

    desc1 = simple_descriptors(I1_gray, y1, x1, n_bins=16, window_size=20)
    desc2 = simple_descriptors(I2_gray, y2, x2, n_bins=16, window_size=20)

    matches_12 = find_correspondences(desc1, desc2)
    matches_21 = find_correspondences(desc2, desc1)

    sym_matches = []
    for i, j in matches_12:
        if matches_21[j][1] == i:
            sym_matches.append([i, j])

    pts1 = np.column_stack((x1, y1))
    pts2 = np.column_stack((x2, y2))

    return pts1, pts2, sym_matches


def ransac_homography(point1, point2, matches, k_iter=150, thresh=3.0):
    matched1 = []
    matched2 = []
    for i, j in matches:
        matched1.append(point1[i])
        matched2.append(point2[j])
    matched1 = np.array(matched1)
    matched2 = np.array(matched2)

    best_inliers = []
    best_iter = 0

    for it in range(k_iter):
        idx = np.random.choice(len(matches), 4, replace=False)
        H = estimate_homography(matched1[idx], matched2[idx])

        inliers = []
        for k in range(len(matches)):
            x1, y1 = matched1[k]
            x2, y2 = matched2[k]
            p = H @ np.array([x1, y1, 1.0])
            if p[2] != 0:
                px = p[0] / p[2]
                py = p[1] / p[2]
                dist = np.sqrt((px - x2) ** 2 + (py - y2) ** 2)
                if dist < thresh:
                    inliers.append(k)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_iter = it + 1

    best_H = estimate_homography(matched1[best_inliers], matched2[best_inliers])
    inlier_matches = []
    for k in best_inliers:
        inlier_matches.append(matches[k])

    return best_H, inlier_matches, best_iter


I1 = cv2.imread('assignment4_material/data/newyork/newyork_a.jpg')
I2 = cv2.imread('assignment4_material/data/newyork/newyork_b.jpg')

I1_vis = cv2.cvtColor(cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
I2_vis = cv2.cvtColor(cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)

point1, point2, matches = find_matches(I1, I2)
H, inlier_matches, best_iter = ransac_homography(point1, point2, matches)

print(f'Matches iniciales: {len(matches)} | Inliers RANSAC: {len(inlier_matches)} | Mejor iteracion: {best_iter}')
print('H estimada con RANSAC:\n', H)

display_matches(I1_vis, I2_vis, point1, point2, inlier_matches, ms=6)
plt.show()

h2, w2 = I2_vis.shape[:2]
I1_warped = cv2.warpPerspective(I1_vis, H, (w2, h2))

plt.subplot(1, 2, 1)
plt.imshow(I2_vis)
plt.title('newyork_b')

plt.subplot(1, 2, 2)
plt.imshow(I1_warped)
plt.title('transformed newyork_a')

plt.tight_layout()
plt.show()

print("How many iterations on average did you need to find a good solution?")
print("Around 20 to 50 iterations, depending on the amount of outliers in the matches")
print()
print("How does the parameter choice for both the keypoint detector and RANSAC itself influence the performance (both quality and speed)?")
print("Keypoint detector:")
print("Small thresh / Small k_size - It generates lots of keypoints. It increases the probability of inliers good placed but it inserts more outliers")
print("High thresh / High k_size - It accelerates the matching because there are less candidates, but if there are so little amount of points, RANSAC can remain with little non-linear inliers")
print("Sigma - Small values localize corners with more precission, but high values aport invariance against noise")
print()
print("RANSAC parameters")
print("k_iter - It affects linealy to the ejecution time.")
print("thresh - If it is too small it discards good inliers with a little bit of noise, and if it is too big it accepts outliers and the homography is worse")
print()

#######################################################################################
#######################################################################################

# Apartado d

def expected_iterations(w, p_fail=0.01, n=4):
    if w <= 0:
        return 1000
    if w >= 1:
        return 1
    k = np.log(p_fail) / np.log(1 - (w ** n))
    return int(np.ceil(k))


def ransac_homography_adaptive(point1, point2, matches, p_fail=0.01, thresh=3.0, max_iter=1000):
    matched1 = []
    matched2 = []
    for i, j in matches:
        matched1.append(point1[i])
        matched2.append(point2[j])
    matched1 = np.array(matched1)
    matched2 = np.array(matched2)

    best_inliers = []
    k_needed = max_iter
    iters_done = 0

    for it in range(max_iter):
        if it >= k_needed:
            break

        iters_done = it + 1
        idx = np.random.choice(len(matches), 4, replace=False)
        H = estimate_homography(matched1[idx], matched2[idx])

        inliers = []
        for k in range(len(matches)):
            x1, y1 = matched1[k]
            x2, y2 = matched2[k]
            p = H @ np.array([x1, y1, 1.0])
            if p[2] != 0:
                px = p[0] / p[2]
                py = p[1] / p[2]
                dist = np.sqrt((px - x2) ** 2 + (py - y2) ** 2)
                if dist < thresh:
                    inliers.append(k)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            w = len(best_inliers) / len(matches)
            k_needed = expected_iterations(w, p_fail=p_fail, n=4)

    best_H = estimate_homography(matched1[best_inliers], matched2[best_inliers])
    w_est = len(best_inliers) / len(matches)

    inlier_matches = []
    for k in best_inliers:
        inlier_matches.append(matches[k])

    return best_H, inlier_matches, w_est, k_needed, iters_done


# Prueba con New York
I1 = cv2.imread('assignment4_material/data/newyork/newyork_a.jpg')
I2 = cv2.imread('assignment4_material/data/newyork/newyork_b.jpg')

point1, point2, matches = find_matches(I1, I2, sigma=1.5, thresh=0.08, k_size=7)
H, inliers, w_est, k_exp, iters_done = ransac_homography_adaptive(point1, point2, matches)

print('New York:')
print(f'Matches totales: {len(matches)} | Inliers: {len(inliers)} | w estimado: {w_est:.2f}')
print(f'Iteraciones esperadas: {k_exp} | Iteraciones ejecutadas: {iters_done}\n')


# Prueba con Graf
I1 = cv2.imread('assignment4_material/data/graf/graf_a_small.jpg')
I2 = cv2.imread('assignment4_material/data/graf/graf_b_small.jpg')

point1, point2, matches = find_matches(I1, I2, sigma=1.5, thresh=0.15, k_size=11)
H, inliers, w_est, k_exp, iters_done = ransac_homography_adaptive(point1, point2, matches)

print('Graf:')
print(f'Matches totales: {len(matches)} | Inliers: {len(inliers)} | w estimado: {w_est:.2f}')
print(f'Iteraciones esperadas: {k_exp} | Iteraciones ejecutadas: {iters_done}\n')

#######################################################################################
#######################################################################################

# Apartado e

def my_warp_perspective(I, H):
    h, w = I.shape[:2]
    out = np.zeros_like(I)
    H_inv = np.linalg.inv(H)

    for y in range(h):
        for x in range(w):
            p = H_inv @ np.array([x, y, 1])
            if p[2] != 0:
                x_src = int(round(p[0] / p[2]))
                y_src = int(round(p[1] / p[2]))
                if 0 <= x_src < w and 0 <= y_src < h:
                    out[y, x] = I[y_src, x_src]

    return out


I1 = cv2.imread('assignment4_material/data/newyork/newyork_a.jpg')
I1_rgb = cv2.cvtColor(I1, cv2.COLOR_BGR2RGB)
H_ny = np.loadtxt('assignment4_material/data/newyork/H.txt')

h, w = I1_rgb.shape[:2]
warped_cv = cv2.warpPerspective(I1_rgb, H_ny, (w, h))
warped_my = my_warp_perspective(I1_rgb, H_ny)

plt.subplot(1, 2, 1)
plt.imshow(warped_cv)
plt.title('cv2.warpPerspective')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(warped_my)
plt.title('my_warp_perspective')
plt.axis('off')

plt.tight_layout()
plt.show()