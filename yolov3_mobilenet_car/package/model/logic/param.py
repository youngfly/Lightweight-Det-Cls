#encoding=utf-8
import os
import configparser
import sys
sys.path.append('../')

cfg_file = configparser.ConfigParser()
cfg_file.read("./detect_cfg.cfg")

class param(object):
	"""docstring for param"""
	def __init__(self):
		self.cfg = 'model/logic/yolov3-mobilenet-UAV.cfg'
		self.names = 'model/logic/car.names'
		self.weights = 'model/weights/last.weights'
		self.source = './data'
		self.output = 'output'
		self.img_size = 512
		#self.conf_thres = 0.3
		self.conf_thres = float(cfg_file.get("detect", "conf_thres"))
		#self.iou_thres = 0.6
		self.iou_thres = float(cfg_file.get("detect", "iou_thres"))
		self.fourcc = 'mp4v'
		self.half = False
		#self.device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
		self.device = 'cpu'
		self.view_img = False
		self.save_txt = False
		self.classes = None
		self.agnostic_nms = False
		self.augment = False
	def __len__(self):
		pass

if __name__ == '__main__':
	a = param()
	print(a.conf_thres)
