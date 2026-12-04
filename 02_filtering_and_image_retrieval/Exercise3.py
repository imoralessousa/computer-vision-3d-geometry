import numpy as np
import cv2
import matplotlib.pyplot as plt
from a2_utils import gauss_noise, sp_noise
import glob

# Apartado a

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

#######################################################################################
#######################################################################################

# Apartado b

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

#######################################################################################
#######################################################################################

# Apartado c

I_1 = cv2.cvtColor(cv2.imread('assignment2_material/dataset/object_01_1.png'), cv2.COLOR_BGR2RGB)
I_2 = cv2.cvtColor(cv2.imread('assignment2_material/dataset/object_02_1.png'), cv2.COLOR_BGR2RGB)
I_3 = cv2.cvtColor(cv2.imread('assignment2_material/dataset/object_03_1.png'), cv2.COLOR_BGR2RGB)

n_bins = 8
hist1 = myhist3(I_1, n_bins).flatten()
hist2 = myhist3(I_2, n_bins).flatten()
hist3 = myhist3(I_3, n_bins).flatten()

metrics = ['l2', 'chi2', 'intersection', 'hellinger']
print("Comparing with object_01_1.png:")
for m in metrics:
    dist1_2 = compare_histograms(hist1, hist2, m)
    dist1_3 = compare_histograms(hist1, hist3, m)
    print(f"Distancia {m} -> obj2: {round(dist1_2, 3)} | vs obj3: {round(dist1_3, 3)}")


plt.subplot(2, 3, 1)
plt.imshow(I_1)
plt.title('object_01_1')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(I_2)
plt.title('object_02_1')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(I_3)
plt.title('object_03_1')
plt.axis('off')

x_axis = np.arange(len(hist1))

plt.subplot(2, 3, 4)
plt.bar(x_axis, hist1, width=4)
plt.ylim([0, 1.0])

plt.subplot(2, 3, 5)
plt.bar(x_axis, hist2, width=4)
plt.ylim([0, 1.0])

plt.subplot(2, 3, 6)
plt.bar(x_axis, hist3, width=4)
plt.ylim([0, 1.0])

plt.tight_layout()
plt.show()

print("Which image (object_02_1.png or object_03_1.png) is more similar to image object_01_1.png considering the L2 distance?")
print("Image object_03_1.png es more similar")
print()
print("How about the other three distances?")
print("We have as well that object_03_1.png is more similar to object_01_1.png")
print()
print("Which color represents the bin?")
print("It represents color black, because in the histogram we have lots of values near 0 which means is black")
print()

#######################################################################################
#######################################################################################

# Apartado d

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
    
n_bins = 8
compute_histograms('assignment2_material/dataset', n_bins)

saved_hists = np.load('histograms.npy')
saved_names = np.load('filenames.npy')

ref_img = 'object_05_4.png'
ref_index = np.where(saved_names == ref_img)[0][0]
ref_hist = saved_hists[ref_index]

metrics = ['l2', 'chi2', 'intersection', 'hellinger']

for m in metrics:
    distances = []
    for i in range(len(saved_hists)):
        dist = compare_histograms(ref_hist, saved_hists[i], m)
        distances.append((dist, saved_names[i], saved_hists[i]))
        
    distances.sort()
    
    best = distances[:6]
        
    for i in range(6):
        dist_val, img_name, img_hist = best[i]
        
        plt.subplot(2, 6, i + 1)
        I = cv2.imread(f"assignment2_material/dataset/{img_name}")
        I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)
        plt.imshow(I)
        plt.title(f"{img_name}\n{m}: {dist_val:.3f}")
        plt.axis('off')
        
        plt.subplot(2, 6, i + 7)
        plt.bar(np.arange(len(img_hist)), img_hist, width=4)
        plt.ylim([0, 1.0])
        
    plt.tight_layout()
    plt.show()

print("Which distance is in your opinion best suited for image retrieval?")
print("Hellinger distance and CHI2 are better for doing histograms because they ponderate better the small bins, making it possible to center as in the real colors of the object and not only in the dark background")
print()
print("How does the retrieved sequence change if you use a different number of bins?")
print("It changes the precission of the system. If you use few bins very different colors will be in the same category, if you use too much the histogram is sparse, similar colors will be in different categories")
print()
print("Is the execution time of histogram calculation affected by the number of bins?")
print("Yes, because increasing the bins amount increments the size of the tridimensional array that has to be assigned in memory and which has to be flattened after")
print()

#######################################################################################
#######################################################################################

# Apartado e

metric = 'hellinger'

unsort = []
for i in range(len(saved_hists)):
    dist = compare_histograms(ref_hist, saved_hists[i], metric)
    unsort.append(dist)
    
unsort = np.array(unsort)

best_index = np.argsort(unsort)[:6] # argsort ordena pero te devuelve los indices que tenían antes ordenados
best_unsort = unsort[best_index]

sort_dist = np.sort(unsort)

best_index_sort = np.arange(6)
best_dist_sort = sort_dist[best_index_sort]

# Unsorted
plt.subplot(1, 2, 1)
plt.plot(unsort, color='steelblue')

plt.plot(best_index, best_unsort, 'o', markerfacecolor='none', markeredgecolor='red') #AI
plt.title('Distances in unordered dataset')

plt.subplot(1, 2, 2)
plt.plot(sort_dist, color='steelblue')
plt.plot(best_index_sort, best_dist_sort, 'o', markerfacecolor='none', markeredgecolor='red')
plt.title('Distances sorted by value')

plt.tight_layout()
plt.show()

#######################################################################################
#######################################################################################

# Apartado f

F = np.zeros(len(saved_hists[0]))
for h in saved_hists:
    F = F + h

F_norm = F / np.sum(F)

plt.bar(np.arange(len(F)), F, width=4)
plt.title('Histogram of the dataset')
plt.show()

lambdas = [10, 50, 100, 500]

f_sorted = np.sort(F_norm)

for l in lambdas:
    weight = np.exp(-l * f_sorted)
    plt.plot(f_sorted, weight, label=f'lambda = {l}')
    
plt.title('Weights vs Frequency')
plt.legend()
plt.show()


l = 50
weights_vector = np.exp(-l * F_norm)

def apply_weights(hist, w):
    weighted_hist = hist * w

    total = np.sum(weighted_hist)
    if total > 0:
        weighted_hist = weighted_hist / total

    return weighted_hist

ref_hist_weighted = apply_weights(ref_hist, weights_vector)

weighted_saved_hists = []
for h in saved_hists:
    w_h = apply_weights(h, weights_vector)
    weighted_saved_hists.append(w_h)

weighted_dist = []
for i in range(len(weighted_saved_hists)):
    dist = compare_histograms(ref_hist_weighted, weighted_saved_hists[i], 'hellinger')
    weighted_dist.append((dist, saved_names[i]))

weighted_dist.sort()
best_weighted_matches = weighted_dist[:6]

unweighted_dist = []
for i in range(len(saved_hists)):
    dist = compare_histograms(ref_hist, saved_hists[i], 'hellinger')
    unweighted_dist.append((dist, saved_names[i]))

unweighted_dist.sort()

for i in range(6):
    print(f"{i}. {unweighted_dist[i][1]} (Dist: {unweighted_dist[i][0]:.3f})")

print()

for i in range(6):
    print(f"{i}. {best_weighted_matches[i][1]} (Dist: {best_weighted_matches[i][0]:.3f})")

x_axis = np.arange(len(ref_hist_weighted))

plt.bar(x_axis, ref_hist_weighted, width=4)
plt.title('Weighted Reference Histogram')
plt.ylim([0, 1.0])
plt.show()

print("Which bins dominate this histogram?")
print("It dominate the first bin, the black one, because in almost all the images of the dataset we have a black background")
print()
print("Did the weighting help with retrieving more relevant results?")
print("Yes, the weighting help the system. Applying the function, very frecuent colors like the black recieve a weight near 0, while the strange colors recieve weights near to 1")
print()