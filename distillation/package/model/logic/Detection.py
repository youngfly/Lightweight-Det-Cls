#encoding=utf-8
import os
import numpy as np
from PIL import Image, ImageDraw
import time
#import tensorflow as tf
import flask

import Config

import argparse

from .models import *  # set ONNX_EXPORT in models.py

from .datasets import *
from .yolo_utils import *


class Point:
    """ 定义点
    """
    def __init__(self, x, y):
        self.x = x
        self.y = y


class Weapon:
    """ 武器目标名称与型号
    """
    def __init__(self, name, prob):
        self.name = name
        self.prob = prob


class OBJTag:
    """ 定义目标
    """
    def __init__(self):
        # 目标类别名称，如'aircraft'、'warship'等
        self.name = None
        # 被检测出的概率
        self.prob = None
        # 图像坐标，里面的存储结果为Point，顺时针方向，如果为矩形，则为左上，右上，右下，左下，左上5个点形成封闭多边形
        self.im_pts = []
        # 地理信息坐标（经纬度形式）
        self.geo_pts = []
        # 长、宽、长宽比、面积、面积与最小外接矩形面积比
        self.length = None
        self.width = None
        self.lw_ratio = None
        self.area = None
        self.fill_ratio = None
        # 旋转角
        self.theta = None
        # 中心点坐标
        self.cx = None
        self.cy = None
        # 可能的型号（识别信息）
        self.weapons = []


class Detection(object):
    """ 目标检基类封装
    """
    def __init__(self, opt, model_path=None, detection_th=0.5):
        self.model_path = model_path
        self.detection_th = detection_th
        self.res_objs = []
        self.tic = None
        self.toc = None
        self.cost_time = None
        self.opt = opt
        self.imgsz = (320, 192) if ONNX_EXPORT else self.opt.img_size  # (320, 192) or (416, 256) or (608, 352) for (height, width)

    def create_network(self):
        
        out, source, weights, half, view_img, save_txt = self.opt.output, self.opt.source, self.opt.weights, self.opt.half, self.opt.view_img, self.opt.save_txt
        webcam = source == '0' or source.startswith('rtsp') or source.startswith('http') or source.endswith('.txt')

        # Initialize
        device = torch_utils.select_device(device='cpu' if ONNX_EXPORT else self.opt.device)
        if os.path.exists(out):
            shutil.rmtree(out)  # delete output folder
        os.makedirs(out)  # make new output folder

        # Initialize model
        self.model = Darknet(self.opt.cfg, self.imgsz)

        # Load weights
        #attempt_download(weights)
        if weights.endswith('.pt'):  # pytorch format
            self.model.load_state_dict(torch.load(weights, map_location=device)['model'])
        else:  # darknet format
            load_darknet_weights(self.model, weights)

        self.model.to(device).eval()   

    def init_tf_det(self):
        if self.det_sess is None:
            return False
        test_file_path = os.path.join(Config.ROOT_FOLDER, "data", "start_det.tif")
        src_img = Image.open(test_file_path)
        # Expand dimensions since the model expects images to have shape: [1, None, None, 3]
        img_batch = np.expand_dims(src_img, axis=0)
        self.det_sess.run(
            [self.det_boxes, self.det_scores, self.det_classes, self.det_num],
            feed_dict={self.img_tensor: img_batch}
        )
        print("Finish tensorflow detection configuration!")
        return True

    def det_img(self, src_img):
        pass

    def res_nms(self, overlap_th):
        """
        :param det_items:
        :param overlap_th:
        :return:
        """
        det_num = len(self.res_objs)
        x1 = np.zeros(det_num, np.float32)
        y1 = np.zeros(det_num, np.float32)
        x2 = np.zeros(det_num, np.float32)
        y2 = np.zeros(det_num, np.float32)
        scores = np.zeros(det_num, np.float32)
        for ii in range(0, det_num):
            obj = self.res_objs[ii]
            # det_item中坐标顺序: x1, y1, 2x, y2
            x1[ii] = obj.im_pts[0].x
            y1[ii] = obj.im_pts[0].y
            x2[ii] = obj.im_pts[2].x
            y2[ii] = obj.im_pts[2].y
            scores[ii] = obj.prob

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        res_idx = []
        while order.size > 0:
            i = order[0]
            res_idx.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr < overlap_th)[0] + 1
            order = order[inds]

        res_items = []
        for ii in res_idx:
            res_items.append(self.res_objs[ii])
        del self.res_objs
        self.res_objs = res_items
        return self.res_objs

    def res_to_clip_imgs(self, src_img, clip_imgs_folder=None):
        if clip_imgs_folder is None:
            return False
        if not os.path.exists(clip_imgs_folder):
            os.mkdir(clip_imgs_folder)
        ii = 0
        for obj in self.res_objs:
            ii = ii + 1
            x1 = obj.im_pts[0].x
            y1 = obj.im_pts[0].y
            x2 = obj.im_pts[2].x
            y2 = obj.im_pts[2].y
            clip_path = os.path.join(clip_imgs_folder, "%d%s"%(ii, Config.IMG_EXTENSION))
            clip_img = src_img[y1:y2, x1:x2, :]
            # cv2.imwrite(clip_path, clip_img, [int(cv2.IMWRITE_JPEG_QUALITY), Config.JPG_QUALITY])
            clip_img = Image.fromarray(clip_img)
            clip_img.save(clip_path, 'JPEG')
        

    def res_to_img(self, src_img, res_img_path=None, format='JPEG'):
        if res_img_path is None:
            return False
        if len(src_img.shape) == 2:
            res_img = np.tile(src_img[:, :, np.newaxis], (1, 1, 3))
        else:
            res_img = src_img
        # draw box and save image
        color_map = {'hand': (0, 0, 255), 'car': (0, 255, 255)}
        for obj in self.res_objs:
            box = np.ones([obj.im_pts[2].y-obj.im_pts[0].y,  obj.im_pts[2].x-obj.im_pts[0].x, 3])*np.array(color_map[obj.name])
            res_img[obj.im_pts[0].y:obj.im_pts[2].y,  obj.im_pts[0].x:obj.im_pts[2].x] = \
                res_img[obj.im_pts[0].y:obj.im_pts[2].y,  obj.im_pts[0].x:obj.im_pts[2].x] * 0.6 + box * 0.4
            # draw.rectangle(
            #     (obj.im_pts[0].x, obj.im_pts[0].y, obj.im_pts[2].x, obj.im_pts[2].y),
            #     color_map[obj.name]
            # )
        # cv2.imwrite(res_img_path, res_img, [int(cv2.IMWRITE_JPEG_QUALITY), Config.JPG_QUALITY])
        res_img = np.array(res_img, dtype=np.uint8)
        res_img = Image.fromarray(res_img)
        res_img.save(res_img_path, format)
        return True


    def print_res(self):
        print("%d objects have been found!" % len(self.res_objs))
        for obj in self.res_objs:
            print("(%s, %.2f) --> (%d, %d, %d, %d)" %
                  (obj.name, obj.prob, obj.im_pts[0].y, obj.im_pts[0].x,
                   obj.im_pts[2].y, obj.im_pts[2].x))

    def time_start(self):
        self.tic = time.time()
        return self.tic

    def time_stop(self):
        self.toc = time.time()
        self.cost_time = (self.toc - self.tic)
        print("Time cost of detection: %d ms" % int(self.cost_time * 1000))
        return self.cost_time

