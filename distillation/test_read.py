import argparse
import os
import configparser

import torch.distributed as dist
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter

import test  # import test.py to get mAP after each epoch
from net_def import *
from utils.datasets import *
from utils.utils import *
from utils.prune_utils import *



def test_new(task_folder):
    t_results_file = os.path.join(task_folder, 'heavy_model/log.txt')
    s_results_file = os.path.join(task_folder, 'light_model/log.txt')
    d_results_file = os.path.join(task_folder, 'distill_model/log.txt')
    print("**************************")
    print("start test heavy model map")
    with open(t_results_file, 'r') as f:
        lines =f .readlines()
        last_line = lines[-1]
        line1 = last_line.split()
        map = line1[10]
        #print(last_line)
        print("map:"+map)
        #f.write(s + '%10.3g' * 7 % results + '\n')  # P, R, mAP, F1, test_losses=(GIoU, obj, cls)
    print("start test light model map")
    with open(s_results_file, 'r') as f:
        lines = f.readlines()
        last_line = lines[-1]
        line1 = last_line.split()
        map = line1[10]
        #print(last_line)
        print("map:"+map)
    print("start test distill model map")
    with open(d_results_file, 'r') as f:
        lines = f.readlines()
        last_line = lines[-1]
        line1 = last_line.split()
        map = line1[10]
        #print(last_line)
        print("map:"+map)
    print("**************************")