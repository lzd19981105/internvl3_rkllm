
import numpy as np
import cv2
import base64
import requests
from rknnlite.api.rknn_lite import RKNNLite
import os
from internvl3.rknn_image_preprocess import dynamic_preprocess


import logging

logging._nameToLevel = {
    'CRITICAL': 50,
    'ERROR': 40,
    'WARNING': 30,
    'INFO': 20,
    'DEBUG': 10,
    'NOTSET': 0,
}
logging._levelToName = {v: k for k, v in logging._nameToLevel.items()}

logging.CRITICAL = 50
logging.ERROR = 40
logging.WARNING = 30
logging.INFO = 20
logging.DEBUG = 10
logging.NOTSET = 0

# from internvl3.internvl3_infer import preprocess_image

def expand2square(img, background_color):
    h, w = img.shape[:2]
    side = max(h, w)
    offset_x = (side - w) // 2
    offset_y = (side - h) // 2
    if len(img.shape) == 3:
        square_img = np.full((side, side, 3), background_color, dtype=img.dtype)
    else:
        square_img = np.full((side, side), background_color, dtype=img.dtype)
    square_img[offset_y:offset_y+h, offset_x:offset_x+w] = img
    return square_img


logger = logging.getLogger("rkllama.rknnlite")

class RKNN(object):
    def __init__(self, model_path: str, height: int = 384, width: int = 384):
        self.model_path = model_path
        self.height = height
        self.width = width
        self.rknn = RKNNLite(verbose=False)
        self.rknn.load_rknn(self.model_path)
        self.rknn.init_runtime()

    def image_preprocess(self, image: str) -> np.ndarray:
        image = load_image(image)
        image = expand2square(image, (127, 127, 127))
        resized = cv2.resize(image, (self.width, self.height))
        resized = resized.astype(np.float32)
        resized = resized[np.newaxis, :, :, :]
        return resized
    
    # internvl3的图片处理方法
    def image_preprocess_internvl3(self, image: str):
        image = load_image(image)
        images = dynamic_preprocess(image)
        return images
    
    # 先用简单的跑通实验，然后在使用复杂的进行
    def infer(self, images: np.ndarray):
        images = [self.image_preprocess(image) for image in images]
        outputs = [self.rknn.inference(inputs=[image], data_type="float32", data_format="nhwc")[0] for image in images]
        concatenated_image_embeddings = np.concatenate(outputs, axis=0)
        return concatenated_image_embeddings

    # add dynamic preprocess images
    def infer_internvl3(self, images: np.ndarray):
        images = [self.image_preprocess_internvl3(image) for image in images] # [[0,1,2,...],[]]
        outputs = [np.concatenate([self.rknn.inference(inputs=[image.astype(np.float32)[np.newaxis,:,:,:]], data_type="float32", data_format="nhwc")[0] for image in ims],axis=1) for ims in images]
        concatenated_image_embeddings = np.concatenate(outputs, axis=0)
        return concatenated_image_embeddings

    def release(self):
        self.rknn.release()

def load_image(source: str):
    """
    Load an image from:
      - a local path
      - a URL
      - a Base64 string
    Returns:
      - image as numpy array (BGR) or None if fails
    """
    img = None
    
    
    if os.path.exists(source):
        img = cv2.imread(source)
    elif source.startswith("http://") or source.startswith("https://"):
        try:
            response = requests.get(source, timeout=10)
            response.raise_for_status()
            img_array = np.frombuffer(response.content, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error("Error loading from URL:", e)
    else:
        try:
            
            if "," in source:
                source = source.split(",")[1]
            img_data = base64.b64decode(source)
            img_array = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error("Error loading from Base64:", e)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

