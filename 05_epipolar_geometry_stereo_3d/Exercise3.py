import numpy as np
import cv2
import matplotlib.pyplot as plt
from a5_utils import *

# Apartado a

def triangulate(pts1, pts2, P1, P2):
    points_3d = []

    for i in range(len(pts1)):
        u1, v1 = pts1[i, 0], pts1[i, 1]
        u2, v2 = pts2[i, 0], pts2[i, 1]

        x1_matrix = np.array([
            [0, -1, v1],
            [1, 0, -u1],
            [-v1, u1, 0]
        ], dtype=np.float64)

        x2_matrix = np.array([
            [0, -1, v2],
            [1, 0, -u2],
            [-v2, u2, 0]
        ], dtype=np.float64)

        eq1 = (x1_matrix @ P1)[:2, :]
        eq2 = (x2_matrix @ P2)[:2, :]

        A = np.vstack((eq1, eq2))

        U, S, VT = np.linalg.svd(A)
        X = VT[-1, :]

        X = X / X[3]
        points_3d.append(X[:3])

    return np.array(points_3d, dtype=np.float64)


idx1 = 0
idx2 = 5

I1 = cv2.imread(f'assignment5_material/data/house/images/house.{idx1:03d}.png')
I2 = cv2.imread(f'assignment5_material/data/house/images/house.{idx2:03d}.png')
I1_rgb = cv2.cvtColor(I1, cv2.COLOR_BGR2RGB)
I2_rgb = cv2.cvtColor(I2, cv2.COLOR_BGR2RGB)

pts1_all = np.loadtxt(f'assignment5_material/data/house/2D/house.{idx1:03d}.corners')
pts2_all = np.loadtxt(f'assignment5_material/data/house/2D/house.{idx2:03d}.corners')
matches = read_matches('assignment5_material/data/house/2D/house.nview-corners', idx1, idx2)

P1 = np.loadtxt(f'assignment5_material/data/house/3D/house.{idx1:03d}.P')
P2 = np.loadtxt(f'assignment5_material/data/house/3D/house.{idx2:03d}.P')

pts1 = []
pts2 = []
for i, j in matches:
    pts1.append(pts1_all[i])
    pts2.append(pts2_all[j])
pts1 = np.array(pts1, dtype=np.float64)
pts2 = np.array(pts2, dtype=np.float64)

X_3d = triangulate(pts1, pts2, P1, P2)

# Transformamos los ejes
T = np.array([
    [-1, 0, 0],
    [0, 0, -1],
    [0, 1, 0]
], dtype=np.float64)

X_plot = (T @ X_3d.T).T

colors = plt.cm.jet(np.linspace(0, 1, len(pts1))) #

fig = plt.figure(figsize=(10, 5))

ax1 = fig.add_subplot(1, 3, 1)
ax1.imshow(I1_rgb)
for i in range(len(pts1)):
    ax1.scatter(pts1[i, 0], pts1[i, 1], color=colors[i], s=25) #
    ax1.text(pts1[i, 0] + 5, pts1[i, 1], str(i), color=colors[i], fontsize=7)
ax1.set_title(f'house.{idx1:03d}')

ax2 = fig.add_subplot(1, 3, 2)
ax2.imshow(I2_rgb)
for i in range(len(pts2)):
    ax2.scatter(pts2[i, 0], pts2[i, 1], color=colors[i], s=25)
    ax2.text(pts2[i, 0] + 5, pts2[i, 1], str(i), color=colors[i], fontsize=7)
ax2.set_title(f'house.{idx2:03d}')

ax3 = fig.add_subplot(1, 3, 3, projection='3d')
for i in range(len(X_plot)):
    ax3.scatter(X_plot[i, 0], X_plot[i, 1], X_plot[i, 2], color=colors[i], s=25)
    ax3.text(X_plot[i, 0], X_plot[i, 1], X_plot[i, 2], str(i), fontsize=7)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')
ax3.set_title('Triangulated 3D points')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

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

    U, S, VT = np.linalg.svd(F_hat)
    S[2] = 0
    F_hat = U @ np.diag(S) @ VT

    F = T2.T @ F_hat @ T1
    return F


def reprojection_error(F, p1, p2):
    x1 = np.array([p1[0], p1[1], 1.0], dtype=np.float64)
    x2 = np.array([p2[0], p2[1], 1.0], dtype=np.float64)

    l2 = F @ x1
    dist2 = abs(l2[0] * x2[0] + l2[1] * x2[1] + l2[2]) / np.sqrt(l2[0] ** 2 + l2[1] ** 2)

    l1 = F.T @ x2
    dist1 = abs(l1[0] * x1[0] + l1[1] * x1[1] + l1[2]) / np.sqrt(l1[0] ** 2 + l1[1] ** 2)

    return (dist1 + dist2) / 2.0


def ransac_fundamental(pts1, pts2, k_iter=1000, thresh=1.0):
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


idx1_b = 0
idx2_b = 2

I1_b = cv2.imread(f'assignment5_material/data/house/images/house.{idx1_b:03d}.png')
I2_b = cv2.imread(f'assignment5_material/data/house/images/house.{idx2_b:03d}.png')

I1_b_rgb = cv2.cvtColor(I1_b, cv2.COLOR_BGR2RGB)
I2_b_rgb = cv2.cvtColor(I2_b, cv2.COLOR_BGR2RGB)
gray1_b = cv2.cvtColor(I1_b, cv2.COLOR_BGR2GRAY)
gray2_b = cv2.cvtColor(I2_b, cv2.COLOR_BGR2GRAY)

P1_b = np.loadtxt(f'assignment5_material/data/house/3D/house.{idx1_b:03d}.P')
P2_b = np.loadtxt(f'assignment5_material/data/house/3D/house.{idx2_b:03d}.P')

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher()

kp1, desc1 = sift.detectAndCompute(gray1_b, None)
kp2, desc2 = sift.detectAndCompute(gray2_b, None)

raw_matches = matcher.knnMatch(desc1, desc2, k=2)

pts1_sift = []
pts2_sift = []
for m, n in raw_matches:
    if m.distance < 0.7 * n.distance:
        pts1_sift.append(kp1[m.queryIdx].pt)
        pts2_sift.append(kp2[m.trainIdx].pt)

pts1_sift = np.array(pts1_sift, dtype=np.float64)
pts2_sift = np.array(pts2_sift, dtype=np.float64)

F_house, inliers_idx, best_it = ransac_fundamental(pts1_sift, pts2_sift, k_iter=1000, thresh=1.0)

inliers1_b = pts1_sift[inliers_idx]
inliers2_b = pts2_sift[inliers_idx]

print(f"House SIFT matches: {len(pts1_sift)} | RANSAC inliers: {len(inliers_idx)} | Best iter: {best_it}")

X_3d_b = triangulate(inliers1_b, inliers2_b, P1_b, P2_b)
X_plot_b = (T @ X_3d_b.T).T

colors_b = plt.cm.jet(np.linspace(0, 1, len(inliers1_b)))

fig = plt.figure(figsize=(10, 5))

ax1 = fig.add_subplot(1, 3, 1)
ax1.imshow(I1_b_rgb)
ax1.scatter(inliers1_b[:, 0], inliers1_b[:, 1], color=colors_b, s=15)
ax1.set_title(f'house.{idx1_b:03d} (SIFT + RANSAC)')

ax2 = fig.add_subplot(1, 3, 2)
ax2.imshow(I2_b_rgb)
ax2.scatter(inliers2_b[:, 0], inliers2_b[:, 1], color=colors_b, s=15)
ax2.set_title(f'house.{idx2_b:03d} (SIFT + RANSAC)')

ax3 = fig.add_subplot(1, 3, 3, projection='3d')
ax3.scatter(X_plot_b[:, 0], X_plot_b[:, 1], X_plot_b[:, 2], color=colors_b, s=15)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')
ax3.set_title('Automatic 3D reconstruction')

plt.tight_layout()
plt.show()

print("Under what circumstances does the triangulation perform poorly?")
print("1. Small baseline: when the two cameras are too close together.")
print("2. Distant points: objects very far from the cameras produce almost parallel rays, degrading accuracy.")
print("3. Noisy 2D matches or outliers: if correspondences are inaccurate, the rays do not intersect near the true 3D point.")
print("4. Collinear points with camera centers: if a 3D point lies on the line connecting both optical centers, the rays coincide and triangulation is degenerate.")
print()