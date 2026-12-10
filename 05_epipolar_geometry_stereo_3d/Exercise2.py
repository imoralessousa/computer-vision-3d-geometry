import numpy as np
import cv2
import matplotlib.pyplot as plt
from a5_utils import *

# Apartado b

def fundamental_matrix(pts1, pts2):
    pts1_norm, T1 = normalize_points(pts1)
    pts2_norm, T2 = normalize_points(pts2)

    A = []
    for i in range(len(pts1_norm)):
        u, v = pts1_norm[i, 0], pts1_norm[i, 1]
        up, vp = pts2_norm[i, 0], pts2_norm[i, 1]
        A.append([u * up, up * v, up, u * vp, v * vp, vp, u, v, 1.0])

    A = np.array(A, dtype=np.float64)
    U, S, VT = np.linalg.svd(A)
    F_hat = VT[-1, :].reshape((3, 3))

    # Forzamos rango 2 poniendo a 0 el menor valor singular
    U, S, VT = np.linalg.svd(F_hat)
    S[2] = 0
    F_hat = U @ np.diag(S) @ VT

    # Desnormalizamos al espacio original de pixeles
    F = T2.T @ F_hat @ T1

    return F


I1 = cv2.imread('assignment5_material/data/house/images/house.007.png')
I2 = cv2.imread('assignment5_material/data/house/images/house.008.png')
I1_rgb = cv2.cvtColor(I1, cv2.COLOR_BGR2RGB)
I2_rgb = cv2.cvtColor(I2, cv2.COLOR_BGR2RGB)

pts1_all = np.loadtxt('assignment5_material/data/house/2D/house.007.corners')
pts2_all = np.loadtxt('assignment5_material/data/house/2D/house.008.corners')
matches = read_matches('assignment5_material/data/house/2D/house.nview-corners', 7, 8)

h1, w1 = I1_rgb.shape[:2]
h2, w2 = I2_rgb.shape[:2]

# Visualizamos las correspondencias cargadas
I_comb = np.hstack((I1_rgb, I2_rgb))
plt.imshow(I_comb)
for i, j in matches:
    x1, y1 = pts1_all[i]
    x2, y2 = pts2_all[j]
    plt.plot([x1, x2 + w1], [y1, y2], 'y-', linewidth=0.8)
    plt.plot(x1, y1, 'ro', markersize=3)
    plt.plot(x2 + w1, y2, 'bo', markersize=3)
plt.title('Loaded matches')
plt.axis('off')
plt.show()

pts1 = []
pts2 = []
for i, j in matches:
    pts1.append(pts1_all[i])
    pts2.append(pts2_all[j])
pts1 = np.array(pts1)
pts2 = np.array(pts2)

F = fundamental_matrix(pts1, pts2)
F_ref = np.loadtxt('assignment5_material/data/house/F_7_8.txt')

print('F estimada (normalizada por F[2,2]):\n', F / F[2, 2])
print('F referencia (F_7_8.txt):\n', F_ref / F_ref[2, 2])

plt.subplot(1, 2, 1)
plt.imshow(I1_rgb)
for i in range(len(pts1)):
    x2 = np.array([pts2[i, 0], pts2[i, 1], 1.0])
    l1 = F.T @ x2
    draw_epiline(l1, h1, w1)
    plt.plot(pts1[i, 0], pts1[i, 1], 'ro', markersize=4)
plt.title('house.007 (epilines)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I2_rgb)
for i in range(len(pts2)):
    x1 = np.array([pts1[i, 0], pts1[i, 1], 1.0])
    l2 = F @ x1
    draw_epiline(l2, h2, w2)
    plt.plot(pts2[i, 0], pts2[i, 1], 'ro', markersize=4)
plt.title('house.008 (epilines)')
plt.axis('off')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado c

def reprojection_error(F, p1, p2):
    x1 = np.array([p1[0], p1[1], 1.0], dtype=np.float64)
    x2 = np.array([p2[0], p2[1], 1.0], dtype=np.float64)

    # Linea epipolar en la imagen derecha a partir de p1
    l2 = F @ x1
    dist2 = abs(l2[0] * x2[0] + l2[1] * x2[1] + l2[2]) / np.sqrt(l2[0] ** 2 + l2[1] ** 2)

    # Linea epipolar en la imagen izquierda a partir de p2
    l1 = F.T @ x2
    dist1 = abs(l1[0] * x1[0] + l1[1] * x1[1] + l1[2]) / np.sqrt(l1[0] ** 2 + l1[1] ** 2)

    return (dist1 + dist2) / 2.0


# a: p1 = [160, 463] y p2 = [128, 437]
p1_test = np.array([160, 463], dtype=np.float64)
p2_test = np.array([128, 437], dtype=np.float64)
err_a = reprojection_error(F, p1_test, p2_test)
print(f"Test (a) - Reprojection error for p1=[160, 463], p2=[128, 437]: {err_a:.4f} px")

# b: puntos de house.007 y house.008
pts1_all = np.loadtxt('assignment5_material/data/house/2D/house.007.corners')
pts2_all = np.loadtxt('assignment5_material/data/house/2D/house.008.corners')
matches = read_matches('assignment5_material/data/house/2D/house.nview-corners', 7, 8)

pts1 = []
pts2 = []
for i, j in matches:
    pts1.append(pts1_all[i])
    pts2.append(pts2_all[j])
pts1 = np.array(pts1)
pts2 = np.array(pts2)

F = fundamental_matrix(pts1, pts2)

errors = []
for i in range(len(pts1)):
    err = reprojection_error(F, pts1[i], pts2[i])
    errors.append(err)

mean_err = np.mean(errors)
print(f"Test (b) - Average symmetric reprojection error: {mean_err:.4f} px")
print()

#######################################################################################
#######################################################################################

# Apartado d

def ransac_fundamental(pts1, pts2, k_iter=500, thresh=1.5):
    best_inliers = []
    best_iter = 0

    for it in range(k_iter):
        idx = np.random.choice(len(pts1), 8, replace=False)
        F_curr = fundamental_matrix(pts1[idx], pts2[idx])

        inliers = []
        for k in range(len(pts1)):
            err = reprojection_error(F_curr, pts1[k], pts2[k])
            if err < thresh:
                inliers.append(k)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_iter = it + 1

    best_F = fundamental_matrix(pts1[best_inliers], pts2[best_inliers])
    return best_F, best_inliers, best_iter


I1_desk = cv2.imread('assignment5_material/data/desk/desk.000.jpg')
I2_desk = cv2.imread('assignment5_material/data/desk/desk.001.jpg')

I1_desk_rgb = cv2.cvtColor(I1_desk, cv2.COLOR_BGR2RGB)
I2_desk_rgb = cv2.cvtColor(I2_desk, cv2.COLOR_BGR2RGB)
gray1_desk = cv2.cvtColor(I1_desk, cv2.COLOR_BGR2GRAY)
gray2_desk = cv2.cvtColor(I2_desk, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher()

kp1, desc1 = sift.detectAndCompute(gray1_desk, None)
kp2, desc2 = sift.detectAndCompute(gray2_desk, None)

raw_matches = matcher.knnMatch(desc1, desc2, k=2)

pts1_desk = []
pts2_desk = []
for m, n in raw_matches:
    if m.distance < 0.75 * n.distance:
        pts1_desk.append(kp1[m.queryIdx].pt)
        pts2_desk.append(kp2[m.trainIdx].pt)

pts1_desk = np.array(pts1_desk, dtype=np.float64)
pts2_desk = np.array(pts2_desk, dtype=np.float64)

F_desk, inliers_idx, best_it = ransac_fundamental(pts1_desk, pts2_desk, k_iter=500, thresh=1.5)

inliers1 = pts1_desk[inliers_idx]
inliers2 = pts2_desk[inliers_idx]

print(f"Matches iniciales (SIFT): {len(pts1_desk)} | Inliers RANSAC: {len(inliers_idx)} | Mejor iteracion: {best_it}")
print("F estimada (desk):\n", F_desk / F_desk[2, 2])

# Vemos las correspondencias inliers
h1_d, w1_d = I1_desk_rgb.shape[:2]
h2_d, w2_d = I2_desk_rgb.shape[:2]

I_desk_comb = np.hstack((I1_desk_rgb, I2_desk_rgb))
plt.imshow(I_desk_comb)
for i in range(len(inliers1)):
    x1, y1 = inliers1[i]
    x2, y2 = inliers2[i]
    plt.plot([x1, x2 + w1_d], [y1, y2], 'y-', linewidth=0.7)
    plt.plot(x1, y1, 'ro', markersize=3)
    plt.plot(x2 + w1_d, y2, 'bo', markersize=3)
plt.title('Desk inlier matches (RANSAC)')
plt.axis('off')
plt.show()

# Dibujamos los keypoints y las lineas epipolares
step = max(1, len(inliers1) // 20)

plt.subplot(1, 2, 1)
plt.imshow(I1_desk_rgb)
for i in range(0, len(inliers1), step):
    x2 = np.array([inliers2[i, 0], inliers2[i, 1], 1.0])
    l1 = F_desk.T @ x2
    draw_epiline(l1, h1_d, w1_d)
    plt.plot(inliers1[i, 0], inliers1[i, 1], 'ro', markersize=4)
plt.title('Desk left (epilines)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(I2_desk_rgb)
for i in range(0, len(inliers2), step):
    x1 = np.array([inliers1[i, 0], inliers1[i, 1], 1.0])
    l2 = F_desk @ x1
    draw_epiline(l2, h2_d, w2_d)
    plt.plot(inliers2[i, 0], inliers2[i, 1], 'ro', markersize=4)
plt.title('Desk right (epilines)')
plt.axis('off')

plt.tight_layout()
plt.show()