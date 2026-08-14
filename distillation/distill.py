# -*- coding: utf-8 -*-

import os
import shutil
import threading
import configparser

from Server.Algorithms import Algorithm, TaskStates
#from model import model_train, model_distill, model_test

import train
import test
import test_read

class Distillator(Algorithm):
    def __init__(self, proj_name, cfg_path='distill_cfg.cfg'):
        super(Distillator, self).__init__(proj_name, cfg_path)
        self.task_thrd = None
        self.task_state = TaskStates.NONE
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)

    def upload_cfg(self):
        shutil.copy('cache/user.cfg', self.cfg_path)
        self.cf.read(self.cfg_path)

    def train(self):
        # TODO: modify the target as your train_model function
        self.task_thrd = threading.Thread(target=self.train_model)
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()

    def test(self):
        # TODO: modify the target as your test_model function
        self.task_thrd = threading.Thread(target=self.test_model)
        self.task_state = TaskStates.INITIAL
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        self.task_state = TaskStates.RUNNING

    def distillation(self):
        # TODO: modify the target as your distill_model function
        self.task_thrd = threading.Thread(target=self.distill_model)
        self.task_state = TaskStates.INITIAL
        self.task_thrd.setDaemon(True)  # 设置为后台线程，这里默认是False，设置为True之后则主线程不用等待子线程
        self.task_thrd.start()
        self.task_state = TaskStates.RUNNING

    def stop(self):
        try:
            if self.task_thrd.is_alive():
                self.task_thrd.join(0)
            return True
        except NameError:
            return True
        except threading.ThreadError:
            return False

    def train_model(self):

        self.task_state = TaskStates.RUNNING
        print('******************************')
        print("Start training teacher model.")
        print('******************************')
        train.train_instance(self.cfg_path, self.task_folder, 'heavy')
        print("Finish training teacher model.")

        print('******************************')
        print("Start training student model.")
        print('******************************')
        train.train_instance(self.cfg_path, self.task_folder, 'light')
        print("Finish training student model.")
        print('******************************')
        # self.task_state = TaskStates.FINISH

    def test_model(self):
        # prepare dataset
        self.task_state = TaskStates.RUNNING

        print("Start testing teacher model.")
        self.heavy_model_param, self.heavy_model_size, self.heavy_model_accuracy = test.test_instance(self.cfg_path,
                                                                                                      self.task_folder, 'heavy')
        print("Finish testing teacher model.")

        print("Start testing student model.")
        self.light_model_param, self.light_model_size, self.light_model_accuracy = test.test_instance(self.cfg_path,
                                                                                                      self.task_folder, 'light')
        print("Finish testing student model.")

        print("Start testing distilled model.")
        _, _, self.distill_accuracy = test.test_instance(self.cfg_path, self.task_folder, 'distill')
        #_, _, distill_accuracy = test.test_instance(self.cfg_path, self.task_folder, 'distill')
        self.distill_model_accuracy = max(self.distill_accuracy, self.distill_model_accuracy)
        print("Finish testing distilled model.")

        # self.task_state = TaskStates.FINISH
    def test_re(self):
        print("test model start")
        test_read.test_new(self.task_folder)
        print("test model finish")



    def distill_model(self):

        self.task_state = TaskStates.RUNNING

        self.train_model()

        print("Start distilling model.")
        self.distill_model_accuracy = train.distill_instance(self.cfg_path, self.task_folder)
        print("Finish distilling model.")

        #self.test_model()
        self.test_re()

        print("Shutil the model for deploying")
        self.copy_tree()
        print("Finish shutiling")

        self.task_state = TaskStates.FINISH

    def get_thread_state(self):
        return self.task_state

    def get_model_info(self):

        flag = self.task_state == TaskStates.FINISH

        self.teacher_network_name = self.cf.get('Model', 'heavy_model')
        self.student_network_name = self.cf.get('Model', 'light_model')

        model_info = {
            'task': ['Distillation', 'Prune', 'Quantization',
                     'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                     ][0],
            'type': ['Classification', 'Detection'][0],
            'task_state': self.get_thread_state(),
            'task_info': self.parse_log() if self.task_state == TaskStates.RUNNING else 'none',
            'task_name': self.proj_name,
            'model_name': self.student_network_name,
            'compression_info': self.get_compression_info() if flag else 'none',
        }
        return model_info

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
        }
        return compres_info

    def parse_log(self):

        task_info = 'none'

        # teacher train log
        if os.path.exists(self.heavy_log_file):
            if task_info == 'none':
                task_info = [["step", "model_name", "train_acc"]]

            with open(self.heavy_log_file) as log_f:
                for lines in log_f.readlines():
                    step, train_acc = lines.split()
                    task_info.append([step, self.teacher_network_name, train_acc])

        # student train log
        if os.path.exists(self.light_log_file):
            if task_info == 'none':
                task_info = [["step", "model_name", "train_acc"]]

            with open(self.light_log_file) as log_f:
                for lines in log_f.readlines():
                    step, train_acc = lines.split()
                    task_info.append([step, self.student_network_name, train_acc])

        # student distill log
        if os.path.exists(self.distill_log_file):
            if task_info == 'none':
                task_info = [["step", "model_name", "train_acc"]]

            with open(self.distill_log_file) as log_f:
                for lines in log_f.readlines():
                    step, train_acc = lines.split()
                    task_info.append([step, 'Distilled {}'.format(self.student_network_name), train_acc])

        return task_info

    def copy_tree(self):
        print(self.task_name)
        target_tree = os.path.join("Tasks", self.task_name, "package")
        shutil.copytree("./package", target_tree)
        print("package is copy")

        # demo
        target_demo = os.path.join("Tasks", self.task_name, "demo")
        shutil.copytree("./demo", target_demo)
        print("demo is copy ")

        #model transfer
        src_weights = os.path.join("Tasks", self.task_name, "distill_model", "best.pt")
        target_weights = os.path.join("Tasks", self.task_name, "package", "model", "weights")
        shutil.copy(src_weights,target_weights)
        print("model is copy")

        #cfg transfer
        cfg_upload = configparser.ConfigParser()
        cfg_upload.read(self.cfg_path)
        cfg_path = cfg_upload.get('Model', 'cfg')

        target_cfg = os.path.join("Tasks", self.task_name, "package", "model", "logic")
        target_cfg = os.path.join(target_cfg, "yolov3-mobilenet-UAV.cfg")
        shutil.copy(cfg_path, target_cfg)
        print("cfg is copy")