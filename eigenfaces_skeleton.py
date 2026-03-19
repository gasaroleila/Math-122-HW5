import matplotlib.pyplot as plt
from skimage import io
import numpy as np
from glob import glob

## Code snippets you'll need in no particular order

#right-hand sides
#1) np.linalg.svd(X,full_matrices=0)
#2) U[:,i]
#3) np.mean(trainingFaces,axis=1)[:,np.newaxis]

# Identify naming pattern of files to be read into Python from glob import glob
dir = '.'
pgm_files = glob(f'{dir}/facedata/training/*.pgm')

# Compute number of image files
M = len(pgm_files)

# Compute size of image files
img=io.imread(pgm_files[0], as_gray=True)
m,n = img.shape

# Initialize matrix whose columns correspond to individual images
trainingFaces = np.zeros((m*n,M))

# Initialize matrix whose tiles correspond to individual images
allPersons = np.zeros((m*int(np.sqrt(M)),n*int(np.sqrt(M))))
count = 0

# Open figure window where you will display the images
fig1 = plt.figure()

# Loop over all image files
for i in range(0,M):

    # Acquire the filename of image i
    filename = pgm_files[i]

    # Read image i into Python as a 64 x 64 matrix
    img=io.imread(filename, as_gray=True)

    trainingFaces[:,i] = img.flatten()

    j = int(count % np.sqrt(M))
    k = int((count-count % np.sqrt(M))/np.sqrt(M))
    allPersons[k*m : (k+1)*m,j*n : (j+1)*n] = img
    count += 1

plt.imshow(allPersons,cmap=plt.cm.gray)
plt.show()

avgFace = np.mean(trainingFaces,axis=1)[:,np.newaxis]

plt.imshow(np.reshape(avgFace,(m,n)),cmap=plt.cm.gray)
plt.show()

# Compute eigenfaces on mean-subtracted training data
print("shape is",avgFace.shape)
print("tile is",np.tile(avgFace,(1,M)).shape)
print("tile is",trainingFaces.shape)
X = trainingFaces - np.tile(avgFace,(1,M))

U, S, VT = np.linalg.svd(X,full_matrices=0)

# Initialize matrix whose tiles correspond to eigenFaces
eigenFaces = np.zeros((m*int(np.sqrt(M)),n*int(np.sqrt(M))))
count = 0

# Loop over all image files
for i in range(0,M):

    # Take ith left singular vector
    img = U[:, i]

    j = int(count % np.sqrt(M))
    k = int((count-count % np.sqrt(M))/np.sqrt(M))
    eigenFaces[k*m : (k+1)*m,j*n : (j+1)*n] = np.reshape(img,(m,n))
    count += 1

plt.imshow(eigenFaces,cmap=plt.cm.gray)
plt.show()

# Compute coefficients of basis to produce original images using the eigenface basis
training_coefficients = U.T @ X

# Reconstruct all 25 training images from eigenface coefficients and plot as grid
reconstructed = avgFace + U @ training_coefficients  # shape (m*n, M)
faces = np.zeros((m*int(np.sqrt(M)), n*int(np.sqrt(M))))
count = 0
for i in range(0, M):
    j = int(count % np.sqrt(M))
    k = int((count - count % np.sqrt(M)) / np.sqrt(M))
    faces[k*m:(k+1)*m, j*n:(j+1)*n] = np.reshape(reconstructed[:, i], (m, n))
    count += 1
plt.imshow(faces, cmap=plt.cm.gray)
plt.title("Training Images Reconstructed Using Eigenface Basis")
plt.show()

# Face recognition
bill_gates_face = io.imread('./facedata/training/Bill_Gates_0010.pgm', as_gray=True)

X_bill_gates = bill_gates_face.flatten()[:, np.newaxis] - avgFace

bill_gates_coefficients = U.T @ X_bill_gates

print(bill_gates_coefficients.shape)
print(training_coefficients.shape)

distances = np.linalg.norm(training_coefficients - bill_gates_coefficients, axis=0)

# The best match
best_match = np.argmin(distances)

# Plot best match
fig, axes = plt.subplots(1, 2)
axes[0].imshow(bill_gates_face, cmap=plt.cm.gray)
axes[0].set_title("Bill Gates")
axes[1].imshow(np.reshape(trainingFaces[:, best_match], (m, n)), cmap=plt.cm.gray)
axes[1].set_title(f"Best Match: image {best_match}")
plt.show()

# Out of sample test
test_img = io.imread('./facedata/test/Clint_Eastwood_0005.pgm', as_gray=True)

test_img_reduced = test_img.flatten()[:, np.newaxis] - avgFace

test_eigenFace_repr = U.T @ test_img_reduced

test_img_distances = np.linalg.norm(training_coefficients - test_eigenFace_repr, axis=0)

test_img_closest_match = np.argmin(test_img_distances)

print("closest match of Clint Eastwood in training set is: ", pgm_files[test_img_closest_match])

#Plot closest match
fig, axes = plt.subplots(1, 2)
axes[0].imshow(test_img, cmap=plt.cm.gray)
axes[0].set_title("Original")
axes[1].imshow(np.reshape(avgFace + U @ test_eigenFace_repr, (m, n)), cmap=plt.cm.gray)
axes[1].set_title(f"EigenFace Representation")
plt.show()
