# -*- coding: utf-8 -*-
# @Time : 2020/7/12 18:40
# @Author : xutao
# @File : Algorithms.py
# @Project : Interface
import os
import shutil
from abc import abstractclassmethod, ABCMeta


class _TaskStates(object):
    def __init__(self):
        self.NONE = 'none'
        self.INITIAL = 'initial'

        self.RUNNING = 'running'
        self.FINISH = 'finish'

        self.ABORT = 'abort'
        self.ERROR = 'error'


class Algorithm(metaclass=ABCMeta):
    def __init__(self, proj_name: str, cfg_path='distill_cfg.cfg'):
        self.proj_name = proj_name
        self.task_name = str(hash(proj_name))
        #self.task_name = str(2711254213449804891)
        self.task_folder = os.path.join('Tasks', self.task_name)
        os.makedirs(self.task_folder, exist_ok=True)

        self.light_model_path = os.path.join(self.task_folder, 'light_model')
        os.makedirs(self.light_model_path, exist_ok=True)

        self.heavy_model_path = os.path.join(self.task_folder, 'heavy_model')
        os.makedirs(self.heavy_model_path, exist_ok=True)

        self.distill_model_path = os.path.join(self.task_folder, 'distill_model')
        os.makedirs(self.distill_model_path, exist_ok=True)

        self.heavy_model_size = -1
        self.light_model_size = -1

        self.heavy_model_accuracy = -1
        self.light_model_accuracy = -1
        self.distill_model_accuracy = -1

        self.heavy_model_param = -1
        self.light_model_param = -1

        self.cfg_path = os.path.join(self.task_folder, 'distill_cfg.cfg')
        shutil.copy(cfg_path, self.cfg_path)

        self.heavy_log_file = os.path.join(self.heavy_model_path, 'log.txt')
        self.light_log_file = os.path.join(self.light_model_path, 'log.txt')
        self.distill_log_file = os.path.join(self.distill_model_path, 'log.txt')

        self.teacher_network_name = ''
        self.student_network_name = ''

        self.tensorboard_dir = ''

    @abstractclassmethod
    def train(self):
        pass

    @abstractclassmethod
    def test(self):
        pass

    '''
    @abstractclassmethod
    def quantize(self):
        pass

    # @abstractclassmethod
    def prune(self):
        pass

    '''

    @abstractclassmethod
    def distillation(self):
        pass

    @abstractclassmethod
    def stop(self):
        pass

    @abstractclassmethod
    def get_model_info(self):
        pass

    # @abstractclassmethod
    def parse_log(self):
        pass

    @abstractclassmethod
    def upload_cfg(cls):
        pass


TaskStates = _TaskStates()
