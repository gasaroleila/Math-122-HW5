import matplotlib.pyplot as plt
from skimage import io
import numpy as np
from glob import glob


# Identify naming pattern of files to be read into Python from glob import glob
dir = '.'
jpg_files = sorted(glob(f'{dir}/1970s_Version/*.jpg'))

# Compute number of image files
M = len(jpg_files)

# Compute size of image files
img=io.imread(jpg_files[0], as_gray=True)
m,n = img.shape


# Initialize matrix whose columns correspond to individual images
trainingDorms = np.zeros((m*n,M))

# Loop over all image files
for i in range(0,M):

    # Acquire the filename of image i
    filename = jpg_files[i]

    # Read image i into Python as a 64 x 64 matrix
    img=io.imread(filename, as_gray=True)

    #insert image as column vector in matrix
    trainingDorms[:,i] = img.flatten()

avgDorm = np.mean(trainingDorms,axis=1)[:,np.newaxis]

#reshape column vector and display image 
img = np.reshape(avgDorm, (m,n))


# Compute eigendorms on mean-subtracted training data
X = trainingDorms - np.tile(avgDorm,(1,M))
U, S, VT = np.linalg.svd(X, full_matrices=0)

# Compute low-rank approximation of up to given value r
# NOTE This plot might take a second to load since it is a lot of images
def low_rank_approximation(r):
    if r > M:
        raise ValueError(f"Can only approximate up to rank M:{M}")
    X_r = U[:, :r] @ np.diag(S[:r]) @ VT[:r, :]
    result = X_r + avgDorm

    # Run low rank movie side by side with original
    _, (ax_orig, ax_approx) = plt.subplots(1, 2)
    ax_orig.set_title('Original')
    ax_approx.set_title(f'Rank-{r} Approximation')
    im_orig = None
    im_approx = None
    for i in range(0, M):
        orig = np.reshape(trainingDorms[:, i], (m, n))
        approx = np.reshape(result[:, i], (m, n))
        if im_orig is None:
            im_orig = ax_orig.imshow(orig, cmap=plt.cm.gray)
            im_approx = ax_approx.imshow(approx, cmap=plt.cm.gray)
        else:
            im_orig.set_data(orig)
            im_approx.set_data(approx)
        plt.pause(.001)
        plt.draw()
    

# CHANGE THE BELOW VARIABLE WITH ANY ARBITRARY RANK UP TO M
rank = 1
low_rank_approximation(rank)
