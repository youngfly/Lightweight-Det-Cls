# -*- coding: utf-8 -*-
# @Time : 2020/7/14 10:20
# @Author : xutao
# @File : demo.py
# @Project : Interface

# change log
# 2020-07-16 xutao
# Add compression_info in get_model_info()
# Add get_compression_info()

# chang log
# 2020-07-28 xutao
# reformat the whole project

import os
import shutil
import threading
import configparser
from multiprocessing import Manager, Process
import requests
import datetime
from config import dest_url
import json
import sys
#reload(sys)
#sys.setdefaultencoding('utf8')

from Server.utils import get_folder_size
from Server.Algorithms import Algorithm, TaskStates
import train
import regular_prune
from config import add_task_url, update_task_url
#import compare
import models
from models import convert
"""
def train_model(self, parm_dict):
    model_loss, self.heavy_model_accuracy, self.heavy_model_size = train.train(self.task_name, self.cfg_path)
    parm_dict['heavy_model_accuracy'] = self.heavy_model_accuracy
    parm_dict['heavy_model_size'] = self.heavy_model_size
    return parm_dict

def prune_model(self, parm_dict):
    print("Start training heavy model.")
    parm_dict = train_model(self, parm_dict)
    print("Finish training heavy model")
    print("Start pruning and testing light model.")
    prune_model_loss, self.light_model_accuracy, self.light_model_size = auto_prune.train(self.task_name,
                                                                                          self.cfg_path)
    print("Finish pruning and testing light model.")
    self.task_state = TaskStates.FINISH

    parm_dict['light_model_accuracy'] = self.light_model_accuracy
    parm_dict['light_model_size'] = self.light_model_size
    parm_dict['task_state'] = self.task_state
"""
def copy_tree(self):
    #将用户上传的package下的文件转移到task对应的package下
    print(self.task_name)
    target_tree = os.path.join("Tasks", self.task_name, "package")
    shutil.copytree("./package", target_tree)

    #demo
    target_demo = os.path.join("Tasks", self.task_name, "demo")
    shutil.copytree("./demo",target_demo)

    weights_tree = os.path.join("Tasks",self.task_name,"package","model","weights")
    os.makedirs(weights_tree)

    #将task下属的light_model的最好的模型转移到package下的model的wights
    src_weights = os.path.join("Tasks", self.task_name, "light_model", "yolov3_mobilenet_car_regular_pruning_0.6percent.weights")
    target_weights = os.path.join("Tasks", self.task_name, "package", "model/", "weights/", 'last.weights')

    # convert and save
    #convert(self.cfg_path, src_weights)
    #shutil.move(src_weights.rsplit('.', 1)[0] + '.pt', target_weights)
    shutil.copy(src_weights,target_weights)

    #获取用户的cfg文件
    cfg_upload = configparser.ConfigParser()
    cfg_upload.read(self.cfg_path)
    prune_percent = cfg_upload.get("prune_para", "prune_rate")

    #cfg_name = "prune_" + prune_percent + "_yolov3-hand.cfg"
    cfg_name = "prune_" + prune_percent + "_yolov3-mobilenet-UAV.cfg"


    src_cfg = os.path.join("Tasks", self.task_name, "light_model", cfg_name)
    target_cfg = os.path.join("Tasks", self.task_name, "package", "model", "logic")

    # 将原先的cfg复制到package包中，并命名为对应backbone+dataset的方式，便于后续的推理。
    target_cfg = os.path.join(target_cfg, "yolov3-mobilenet-UAV.cfg")

    shutil.copy(src_cfg, target_cfg)


def train_model(self):
    #training with sparsity
    train.train_instance(self.task_name, self.cfg_path,self.model_path ,sparse_flag=0, finetune=0 )

def prune_model(self):
    self.update_task_state(state=TaskStates.RUNNING)
    try:
        print("Start training heavy model.")
        train.train_instance(self.task_name, self.cfg_path, self.model_path,sparse_flag=0, finetune=0 )
        print("Finish training heavy model")


        '''
        prune the train model
        '''
        print("Start pruning and testing light model.")
        regular_prune.regular_prune_instance(self.task_name, self.cfg_path)
        print("Finish pruning and testing light model.")

        #print("finetune the pruned model")
        #train.train_instance(self.proj_name, self.cfg_path, 0, finetune=1)
        #print("Finish finetuning")

        #print("Compare the original model and pruned model")
        #compare.compare(self.task_name, self.cfg_path)
        #print("Finish the comparision between original model and pruned model")

        print("Shutil the model for deploying")
        copy_tree(self)
        print("Finish shutiling")
        #self.task_state = TaskStates.FINISH
        self.update_task_state(state=TaskStates.FINISH)


        #self.add_model_to_db
        self.get_model_info()
        self.update_model_info()
    # self.task_state = TaskStates.FINISH
    except:
        self.update_task_state(state=TaskStates.ERROR)


    #print(self.task_state)

def add_model_to_db(proj_name, ):
    task_info = {
        'TaskTime' : datetime.datetime.now(),
        'TaskName' : proj_name,
        'TaskType': 'Increment',
        'TaskState': TaskStates.NONE,

        'ModelName': 'yolo',
        'ModelType': 'Detection',
        }

    try:
        result = requests.post(add_task_url, task_info)
        js_dict = json.loads(result.content)

        print('add task: ', js_dict)
        return js_dict
    except:
        print('add task error')
        return ''


class Pruner(Algorithm):
    def __init__(self, proj_name, cfg_path='prune_cfg.cfg', task_id=0):
        super(Pruner, self).__init__(proj_name, cfg_path, task_id)
        self.task_thrd = None
        self.task_state = TaskStates.NONE
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)
        #self.model_path = None

    def update_model_info(self):
        compression_info = []
        compression_info_file = os.path.join("Tasks", self.task_name, "model_before_after.txt")
        light_model_file = os.path.join("Tasks",self.task_name,"light_model/yolov3_mobilenet_car_regular_pruning_0.6percent.weights")
        heavy_model_file = os.path.join("Tasks",self.task_name,"heavy_model/last.pt")
        heavy_size = os.path.getsize(heavy_model_file)/float(1024 * 1024)
        light_size = os.path.getsize(light_model_file) / float(1024 * 1024)

        print(compression_info_file)
        with open(compression_info_file) as comp_f:
            for lines in comp_f.readlines():
                temp_info = lines.split()
                compression_info.append(temp_info)
        comp_f.close()

        compres_info = {
            # TODO:
            # if the num of parameter is difficult to acquire, JUST set it as the model_size(MB).
            "heavy_model_accuracy": 100 * float(compression_info[1][1]),  # test mAp of heavy model
            "light_model_accuracy": 100 * float(compression_info[1][2]),  # test mAp of light model

            "heavy_model_parameter": str(int(int(compression_info[2][1]) / (1024 * 1024))) + 'M',
            # num of parameter in heavy model
            'light_model_parameter': str(int(int(compression_info[2][2]) / (1024 * 1024))) + 'M',
            # num of parameter in light model

            # "heavy_model_inference": float(compression_info[3][1]), #inference time of heavy model
            # "light_model_inference": float(compression_info[3][2]), #inference time of light model

            "heavy_model_size": str(float(heavy_size)) + 'MB',  # inference time of heavy model
            "light_model_size": str(float(light_size)) + 'MB',  # inference time of light model
            # "light_model_size_new": str(float(light_size))+'mb',  # inference time of light model
        }


        task_info = {
            'TaskID': self.task_id,
            'TaskState': self.task_state,
            'TaskInfo': self.task_info,
            'ModelFolder': os.path.join(os.getcwd(), self.task_folder, 'package'),

            'HeavyModelParameter': float(int(compression_info[2][1]) / (1024 * 1024)),
            'LightModelParameter': float(int(compression_info[2][2]) / (1024 * 1024)),
            'HeavyModelSize': float(heavy_size),
            'LightModelSize': float(light_size),
            'HeavyModelAccuracy': 100 * float(compression_info[1][1]),
            'LightModelAccuracy': 100 * float(compression_info[1][2]),
        }
        print(self.task_info)
        try:
            result = requests.post(update_task_url, task_info)
            js_dict = json.loads(result.content)
            print('update task: ', js_dict)
        except:
            print('update task info error.')

    def update_task_state(self, state):
        self.task_state = state
        task_info = {
            'TaskID': self.task_id,
            'TaskState': self.task_state,
        }
        print(task_info)
        try:
            result = requests.post(update_task_url, task_info)
            js_dict = json.loads(result.content)
            print('update task state: ', js_dict)
        except:
            print('update task state error.')

    def add_model_to_db(self):

        model_info = {
            'task_name': self.proj_name,
            'model_name': 'yolov3',
            'model_type': 'detection',
            'model_folder': os.path.join(os.getcwd(),self.task_folder,'package'),
        }
        result = requests.post(dest_url, model_info)

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)
        self.cf.read(self.cfg_path)

    def upload_model(self):
        shutil.copy('cache/model.pt', self.model_path)

    def prune(self):
        # TODO: modify the target as your quantize_model function
        #self.task_thrd = threading.Thread(target=self.slaver)
        self.task_thrd = threading.Thread(target=prune_model, args=(self,))
        #self.task_state = TaskStates.INITIAL
        self.update_task_state(state=TaskStates.INITIAL)
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        #self.task_state = TaskStates.RUNNING
        self.update_task_state(state=TaskStates.RUNNING)

    def stop(self):
        try:
            if self.task_thrd.is_alive():
                self.task_thrd.join()  # TODO: 取消参数0，实现子线程完成再进行主线程
                self.task_state = TaskStates.ABORT
            return True
        except NameError:
            return True
        except threading.ThreadError:
            return False
    """
    def slaver(self):
        self.task_state = TaskStates.RUNNING
        parm_dict = Manager().dict()
        worker_thrd = Process(target=prune_model, args=(self, parm_dict))
        worker_thrd.daemon = False
        worker_thrd.start()
        worker_thrd.join()
        self.task_state = TaskStates.FINISH
        self.update_parm(dict(parm_dict))
    """
    def slaver(self):
        self.task_state = TaskStates.RUNNING
        worker_thrd = Process(target=prune_model, args=(self,))
        worker_thrd.daemon = False
        worker_thrd.start()
        worker_thrd.join()
        self.task_state = TaskStates.FINISH

    def get_thread_state(self):
        return self.task_state

    """
    def get_model_info(self):
        flag = self.task_state == TaskStates.FINISH

        cf = configparser.ConfigParser()
        cf.read(self.cfg_path)

        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][1],
            'type': ['Classification', 'Detection'][0],
            'task_state': self.get_thread_state(),
            'task_info': self.parse_log() if self.task_state == TaskStates.RUNNING else 'none',
            'task_name': self.proj_name,
            'model_name': cf.get('model', 'network'),
            'compression_info': self.get_compression_info() if flag else 'none',
        }
        return model_info
    """
    def get_model_info(self):
        
        flag = self.task_state == TaskStates.FINISH
        print(flag)
        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][1],
            'type': ['Classification', 'Detection'][1],
            #'is_runing': self.task_thrd.is_alive(),
            #'task_state': self.get_thread_state() if self.task_state == TaskStates.RUNNING else 'none',
            'task_state': self.get_thread_state(),
            'task_info': self.parse_log(),
            'task_type': 'Prune',
            'model_name': 'yolov3-moilenet',
            'model_type': ['Classification', 'Detection'][1],
            'compression_info': self.get_compression_info() if flag else 'none',
        }

        return model_info
    """
    def get_compression_info(self):

        compres_info = {
            # if the num of parameter is difficult to acquire, JUST set it as the model_size(MB).
            'heavy_model_parameter': float(self.heavy_model_size),  # num of params in the original heavy model.
            'light_model_parameter': float(self.light_model_size),  # num of params in the new slim model.

            'heavy_model_size': float(self.heavy_model_size),
            # MB of the .pth/.pb/.ckpt file    in the storage space, such as 224 MB.
            'light_model_size': float(self.light_model_size),
            # MB of the .pth/.pb/.ckpt/.tflite in the storage space, such as 18 MB.

            # accuracy for classification, mAP for object detection.
            'heavy_model_accuracy': float(self.heavy_model_accuracy),  # accuracy of the original heavy model.
            'light_model_accuracy': float(self.light_model_accuracy),  # accuracy of the new slim model.

            # 'test_img_size': self.test_images.shape,  # the size of images to test your model fps in the test_model function.
            # 'heavy_model_fps': 15,  # fps speed of the original heavy model.
            # 'light_model_fps': 40,  # fps speed of the new slim model.
        }
        return compres_info
    """
    def get_compression_info(self):
        compression_info = []
        compression_info_file = os.path.join("Tasks", self.task_name, "model_before_after.txt")
        light_model_file = os.path.join("Tasks",self.task_name,"light_model/yolov3_mobilenet_car_regular_pruning_0.6percent.weights")
        heavy_model_file = os.path.join("Tasks",self.task_name,"heavy_model/last.pt")
        heavy_size = os.path.getsize(heavy_model_file)/float(1024 * 1024)
        light_size = os.path.getsize(light_model_file) / float(1024 * 1024)

        print(compression_info_file)
        with open(compression_info_file) as comp_f:
            for lines in comp_f.readlines():
                temp_info = lines.split()
                compression_info.append(temp_info)
        comp_f.close()

        compres_info = {
            # TODO:
            # if the num of parameter is difficult to acquire, JUST set it as the model_size(MB).
            "heavy_model_accuracy": 100*float(compression_info[1][1]),   #test mAp of heavy model
            "light_model_accuracy": 100*float(compression_info[1][2]),   #test mAp of light model

            "heavy_model_parameter": str(int(int(compression_info[2][1])/(1024*1024)))+'M', #num of parameter in heavy model
            'light_model_parameter': str(int(int(compression_info[2][2])/(1024*1024)))+'M', #num of parameter in light model

            #"heavy_model_inference": float(compression_info[3][1]), #inference time of heavy model
            #"light_model_inference": float(compression_info[3][2]), #inference time of light model

            "heavy_model_size": str(float(heavy_size))+'MB',  # inference time of heavy model
            "light_model_size": str(float(light_size))+'MB',  # inference time of light model
            #"light_model_size_new": str(float(light_size))+'mb',  # inference time of light model
        }
        
        return compres_info
    """
    def parse_log(self):

        if not os.path.exists(self.log_file):
            # print(self.log_file, 'does not exists.')
            return 'none'

        task_info = [["step", "loss", "regularization_loss", "train_acc"]]
        with open(self.log_file) as log_f:
            for lines in log_f.readlines():
                prune_train_info = lines.split()
                task_info.append(prune_train_info)
        log_f.close()

        return task_info
    """
    def parse_log(self):
        
        self.log_file = os.path.join("Tasks", self.task_name, "heavy_model", self.task_name+ "_batch_lg.txt")
        
        if not os.path.exists(self.log_file):
            # print(self.log_file, 'does not exists.')
            return 'none'

        #task_info = [["P", "R", "mAP", "F1", "GIoU", "obj", "cls"]]
        task_info = [["iter", "model_name", "train_loss"]]
        with open(self.log_file) as log_f:
            for lines in log_f.readlines():
                iter, prune_train_info = lines.split()
                task_info.append([iter,'yolov3_mobilenet',prune_train_info])
        log_f.close()
        
        return task_info

if __name__ == '__main__':
    prune = Pruner("yolov3_mobilenet_car")
    copy_tree(prune)