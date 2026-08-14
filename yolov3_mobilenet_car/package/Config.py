#encoding=utf-8
import os

# 根目�?
ROOT_FOLDER = os.path.dirname(__file__)
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
DEVICE = '1'

# camera control
UAV_CAMERA = None
CAMERA_INTERVAL = 0.05
CAMERA_IMG = None
CAMERA_IMG_WIDTH = 1366
CAMERA_IMG_HEIGHT = 768
CAMERA_IMG_INDEX = 0

# detection instance
CAR_DET = None
DEBUG_FLAG = False

# image format
IMG_EXTENSION = ".jpg"
JPG_QUALITY = 20

# Response time (ms)
RESPONSE_TIME = 300
MULTI_USER_FLAG = True
