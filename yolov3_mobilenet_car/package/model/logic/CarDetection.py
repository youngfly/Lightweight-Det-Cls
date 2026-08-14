#encoding=utf-8
from __future__ import absolute_import, division, print_function

import numpy as np
import os
import sys
#import tensorflow as tf
import time
import configparser
import argparse

sys.path.insert(0, "..")
import Config
from model.logic.Detection import Detection
from model.logic.Detection import OBJTag
from model.logic.Detection import Point
from model.logic.util import get_file_names

from .models import *
from .datasets import *
from .yolo_utils import *

cfg_file = configparser.ConfigParser()
cfg_file.read("./detect_cfg.cfg")


class CarDetection(Detection):
    """ 车辆目标检测类
    """
    def __init__(self, opt, detection_th=0.5):
        self.model_path = os.path.join(Config.ROOT_FOLDER, "model/weights", "last.pt")
        Detection.__init__(self, opt, self.model_path, detection_th)

        super(CarDetection, self).__init__(opt, self.model_path, detection_th)

        self.model = None

        self.img_tensor = None
        self.det_boxes = None
        self.det_scores = None
        self.det_classes = None
        self.det_num = None
        self.det_sess = None
        self.sample_size_w = 640
        self.sample_size_h = 360
        self.batch_size = 1
        self.overlap_size = 0
        self.current_time = None
        self.last_time = None

    def create_network(self):
        if self.img_tensor is not None:
            return

        # Detection.create_network(self)
        super(CarDetection, self).create_network()

    def det_img(self, source):
        self.dataset = LoadImages(source, img_size=self.imgsz)
        #names = load_classes(self.opt.names)
        labels_names = cfg_file.get("detect", "label_map")
        names = labels_names.split(',')
        colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(names))]

        # Run inference
        t0 = time.time()
        webcam = source == '0' or source.startswith('rtsp') or source.startswith('http') or source.endswith('.txt')
        #device = torch_utils.select_device(device='cpu' if ONNX_EXPORT else self.opt.device)
        device = torch_utils.select_device(device=Config.DEVICE)

        img = torch.zeros((1, 3, self.imgsz, self.imgsz), device=device)  # init img
        #_ = model(img.half() if self.opt.half else img.float()) if device.type != 'cpu' else None  # run once
        _ = self.model(img.half() if self.opt.half else img.float()) if device.type != 'cpu' else None  # run once
        
        del self.res_objs
        self.res_objs = []

        for path, img, im0s, vid_cap in self.dataset:
            img = torch.from_numpy(img).to(device)
            img = img.half() if self.opt.half else img.float()  # uint8 to fp16/32
            img /= 255.0  # 0 - 255 to 0.0 - 1.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            # Inference
            t1 = torch_utils.time_synchronized()
            pred = self.model(img, augment=self.opt.augment)[0]

            t2 = torch_utils.time_synchronized()

            # to float
            if self.opt.half:
                pred = pred.float()

            # Apply NMS
            pred = non_max_suppression(pred, self.opt.conf_thres, self.opt.iou_thres,
                                       multi_label=False, classes=self.opt.classes, agnostic=self.opt.agnostic_nms)

            # Apply Classifier
            """
            if classify:
                pred = apply_classifier(pred, modelc, img, im0s)
            """

            # Process detections
            save_img = True
            for i, det in enumerate(pred):  # detections for image i
                if webcam:  # batch_size >= 1
                    p, s, im0 = path[i], '%g: ' % i, im0s[i].copy()
                else:
                    p, s, im0 = path, '', im0s

                save_path = str(Path(self.opt.output) / Path(p).name)
                s += '%gx%g ' % img.shape[2:]  # print string
                gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  #  normalization gain whwh
                if det is not None and len(det):
                    # Rescale boxes from imgsz to im0 size
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                    # Print results
                    for c in det[:, -1].unique():
                        n = (det[:, -1] == c).sum()  # detections per class
                        s += '%g %ss, ' % (n, names[int(c)])  # add to string

                    # Write results
                    for *xyxy, conf, cls in det:
                        """
                        if save_txt:  # Write to file
                            xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                            with open(save_path[:save_path.rfind('.')] + '.txt', 'a') as file:
                                file.write(('%g ' * 5 + '\n') % (cls, *xywh))  # label format
                        """

                        obj = OBJTag()
                        obj.name = names[int(cls)]
                        obj.prob = conf
                        a0 = int(xyxy[0].item())
                        a1 = int(xyxy[1].item())
                        a2 = int(xyxy[2].item())
                        a3 = int(xyxy[3].item())
                        obj.im_pts.append(Point(a0,a1))
                        obj.im_pts.append(Point(a2,a1))
                        obj.im_pts.append(Point(a2,a3))
                        obj.im_pts.append(Point(a0,a3))
                        obj.im_pts.append(Point(a0,a1))
                        
                        self.res_objs.append(obj)
                        #obj.append([[a0,a1],[a2,a1],[a2,a3],[a0,a3],[a0,a1]])
                        if save_img or view_img:  # Add bbox to image
                            label = '%s %.2f' % (names[int(cls)], conf)

                            """

                            print("***************************")
                            print(xyxy)
                            print(label)
                            print("++++++++++++++++++++++")
                            print(cls)
                            print(names[int(cls)])
                            print("***************************")
                            """
                            plot_one_box(xyxy, im0, label=label, color=colors[int(cls)])

                # Print time (inference + NMS)
                print('%sDone. (%.3fs)' % (s, t2 - t1))

                """
                # Stream results
                if view_img:
                    print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
                    cv2.imshow(p, im0)
                    if cv2.waitKey(1) == ord('q'):  # q to quit
                        raise StopIteration
                """

                # Save results (image with detections)
                """
                if save_img:
                    if self.dataset.mode == 'images':
                        cv2.imwrite(save_path, im0)
                    else:
                        if vid_path != save_path:  # new video
                            vid_path = save_path
                            if isinstance(vid_writer, cv2.VideoWriter):
                                vid_writer.release()  # release previous video writer

                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*opt.fourcc), fps, (w, h))
                        vid_writer.write(im0)
                """

        """
        if save_txt or save_img:
            print('Results saved to %s' % os.getcwd() + os.sep + out)
            if platform == 'darwin':  # MacOS
                os.system('open ' + save_path)
        """

        print('Done. (%.3fs)' % (time.time() - t0))
        return self.res_objs

    """
    def det_img(self, src_img):
        if len(src_img.shape) == 2:
            src_img = np.tile(src_img[:, :, np.newaxis], (1, 1, 3))
        [img_h, img_w, img_c] = src_img.shape
        if img_h < self.sample_size_h or img_w < self.sample_size_w:
            print("The size of input source image is too small!")
            return []

        self.time_start()

        img_batches = [src_img]
        img_batch = np.asarray(img_batches)
        (boxes, scores, classes, num) = self.det_sess.run(
                [self.det_boxes, self.det_scores, self.det_classes, self.det_num],
                feed_dict={self.img_tensor: img_batch} )
        print(boxes)

        del self.res_objs
        self.res_objs = []

        for (box, score, car_class) in zip(boxes[0], scores[0], classes[0]):
            if score < 0.5:
                continue
            obj = OBJTag()
            if car_class == 2.0:
                obj.name = 'military'
            else:
                obj.name = 'car'

            obj.prob = score
            r_h = Config.CAMERA_IMG_HEIGHT/self.sample_size_h
            r_w = Config.CAMERA_IMG_WIDTH/self.sample_size_w
                    # 按照左上、右上、右下、左下及左上的顺序形成闭环， box中顺序： y1 x1 y2 x2
            obj.im_pts.append(Point(int(self.sample_size_w * box[1]*r_w),
                                            int(self.sample_size_h * box[0]*r_h)))
            obj.im_pts.append(Point(int(self.sample_size_w * box[3]*r_w),
                                            int(self.sample_size_h * box[0]*r_h)))
            obj.im_pts.append(Point(int(self.sample_size_w * box[3]*r_w),
                                            int(self.sample_size_h * box[2]*r_h)))
            obj.im_pts.append(Point(int(self.sample_size_w * box[1]*r_w),
                                            int(self.sample_size_h * box[2]*r_h)))
            obj.im_pts.append(Point(int(self.sample_size_w * box[1]*r_w),
                                            int(self.sample_size_h * box[0]*r_h)))
            self.res_objs.append(obj)

        if self.overlap_size > 0:
            self.res_nms(0.3)

        self.time_stop()
        return self.res_objs
    """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Clear resource of CarDetection!")
        self.det_sess.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='Tasks/task_name1/light_model/prune_0.5_yolov3-hand.cfg', help='*.cfg path')
    #parser.add_argument('--cfg', type=str, default='cfg/yolov3/yolov3-hand.cfg', help='*.cfg path')
    parser.add_argument('--names', type=str, default='data/oxfordhand.names', help='*.names path')
    parser.add_argument('--weights', type=str, default='Tasks/task_name1/light_model/best.pt', help='weights path')
    #parser.add_argument('--weights', type=str, default='Tasks/task_name1/heavy_model/best.pt', help='weights path')
    parser.add_argument('--source', type=str, default='data/samples', help='source')  # input file/folder, 0 for webcam
    parser.add_argument('--output', type=str, default='output', help='output folder')  # output folder
    parser.add_argument('--img-size', type=int, default=512, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.3, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.6, help='IOU threshold for NMS')
    parser.add_argument('--fourcc', type=str, default='mp4v', help='output video codec (verify ffmpeg support)')
    parser.add_argument('--half', action='store_true', help='half precision FP16 inference')
    parser.add_argument('--device', default='', help='device id (i.e. 0 or 0,1) or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    opt = parser.parse_args()
    opt.cfg = list(glob.iglob('./**/' + opt.cfg, recursive=True))[0]  # find file
    opt.names = list(glob.iglob('./**/' + opt.names, recursive=True))[0]  # find file
    a = CarDetection()
    print(a.opt)
