import numpy as np
import cv2
import matplotlib.pyplot as plt
from auxiliar import *
from a4_utils import *

# Apartado a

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

I1 = cv2.imread('assignment4_material/data/graf/graf_a_small.jpg')
I2 = cv2.imread('assignment4_material/data/graf/graf_b_small.jpg')

I1_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
I2_gray = cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0

I1_vis = cv2.cvtColor(cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
I2_vis = cv2.cvtColor(cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)

_, x1, y1 = harris_points(I1, sigma=1.0, thresh=0.25, alpha=0.06, k_size=15)
_, x2, y2 = harris_points(I2, sigma=1.0, thresh=0.25, alpha=0.06, k_size=15)

desc1 = simple_descriptors(I1_gray, y1, x1, n_bins=16, window_size=20)
desc2 = simple_descriptors(I2_gray, y2, x2, n_bins=16, window_size=20)

matches = find_correspondences(desc1, desc2)

point1 = np.column_stack((x1, y1))
point2 = np.column_stack((x2, y2))

display_matches(I1_vis, I2_vis, point1, point2, matches)
plt.show()

#######################################################################################
#######################################################################################

# Apartado b

def find_matches(I1, I2):
    I1_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    I2_gray = cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0

    _, x1, y1 = hessian_points(I1, sigma=2.5, thresh=0.25, k_size=15)
    _, x2, y2 = hessian_points(I2, sigma=2.5, thresh=0.25, k_size=15)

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


I1 = cv2.imread('assignment4_material/data/graf/graf_a_small.jpg')
I2 = cv2.imread('assignment4_material/data/graf/graf_b_small.jpg')

I1_vis = cv2.cvtColor(cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
I2_vis = cv2.cvtColor(cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)

point1, point2, matches = find_matches(I1, I2)

display_matches(I1_vis, I2_vis, point1, point2, matches, ms=6)
plt.show()

print("What do you notice when visualizing the correspondences? How accurate are the matches?")
print("That we are now avoiding lots of outliers and that the total amount of matches decrease lightly but the precission is very high")

#######################################################################################
#######################################################################################

# Apartado c

cap = cv2.VideoCapture('assignment4_material/video.mp4')
ret, frame1 = cap.read()

h, w = frame1.shape[:2]
new_w = 640
new_h = int(h * new_w / w)
frame1 = cv2.resize(frame1, (new_w, new_h))

gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher()
keypoint_ref, descript_ref = sift.detectAndCompute(gray1, None)

fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('stabilized_video.mp4', fourcc, fps, (new_w, new_h))
out.write(frame1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (new_w, new_h))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    keypoint_curr, descript_curr = sift.detectAndCompute(gray, None)
    matches = matcher.knnMatch(descript_curr, descript_ref, k=2)

    points_curr = []
    points_ref = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            points_ref.append(keypoint_curr[m.queryIdx].pt)
            points_curr.append(keypoint_ref[m.trainIdx].pt)

    if len(points_curr) >= 4:
        points_curr = np.array(points_curr, dtype=np.float32)
        points_ref = np.array(points_ref, dtype=np.float32)
        M, _ = cv2.estimateAffine2D(points_ref, points_curr)
        res = cv2.warpAffine(frame, M, (new_w, new_h))
    else:
        res = frame

    out.write(res)
    cv2.imshow('Video', np.hstack((frame, res)))
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()