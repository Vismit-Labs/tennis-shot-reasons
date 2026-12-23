import sys; sys.path.insert(0,'.'); from ball import cands; import cv2, numpy as np
a=cands('video/part_1.mp4',88,696,lambda i:i,cv2.imread('m209.png'),0,60); np.save('ballNall.npy',a); print(a.shape)
