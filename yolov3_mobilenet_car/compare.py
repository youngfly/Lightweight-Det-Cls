#compare the metric of the pruned model with finetuning and original model
#created by @ygzhu
#2020/08/26

from models import *
from utils.utils import *
import torch
import numpy as np
from copy import deepcopy
from test import test
from terminaltables import AsciiTable
import time
from utils.utils import *
from utils.prune_utils import *
import os
import argparse
import configparser

parser = argparse.ArgumentParser()
parser.add_argument('--cfg', type=str, default='cfg/yolov3-mobilenet/yolov3-mobilenet-UAV.cfg', help='cfg file path')
parser.add_argument('--data', type=str, default='data/car.data', help='*.data file path')
parser.add_argument('--weights', type=str, default='weights/last.pt', help='sparse model weights')
parser.add_argument('--percent', type=float, default=0.5, help='global channel prune percent')
parser.add_argument('--img_size', type=int, default=608, help='inference size (pixels)')
parser.add_argument('--pretrain', '-pt', dest='pt', action='store_false',
                    help='use pretrain model')
opt = parser.parse_args()
#print(opt)
eval_model = lambda model: test(model=model, cfg=opt.cfg, data=opt.data, imgsz=opt.img_size)

obtain_num_parameters = lambda model: sum([param.nelement() for param in model.parameters()])

def obtain_avg_forward_time(input, model, repeat=200):
    model.eval()
    start = time.time()
    with torch.no_grad():
        for i in range(repeat):
            output = model(input)
    avg_infer_time = (time.time() - start) / repeat

    return avg_infer_time, output

def compare(proj_name, cfg_path):
    cfg_upload = configparser.ConfigParser()
    cfg_upload.read(cfg_path)
    percent = float(cfg_upload.get("prune_para", "prune_rate"))
    #percent = opt.percent
    # 指定GPU
    # torch.cuda.set_device(2)

    filter_switch = [8, 16, 32, 64, 128, 256, 512, 1024]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Darknet(opt.cfg).to(device)

    #load the last.pt for pruning --added by @ygzhu
    #读取last.pt模型,对于剪枝的模型，获取模型的地址
    opt.weights = os.path.join("Tasks", proj_name, "heavy_model", "last.pt")
    #如果是pt模型
    if opt.weights:
        if opt.weights.endswith(".pt"):
            #读取模型的地址
            model.load_state_dict(torch.load(opt.weights, map_location=device)['model'])
        else:
            _ = load_darknet_weights(model, opt.weights)

    data_config = parse_data_cfg(opt.data)

    valid_path = data_config["valid"]
    class_names = load_classes(data_config["names"])
    """
    将原来的方法更改为全局变量
        eval_model = lambda model: test(model=model, cfg=opt.cfg, data=opt.data, imgsz=opt.img_size)

        obtain_num_parameters = lambda model: sum([param.nelement() for param in model.parameters()])
    """
    # 这个不应该注释掉，等会要恢复
    
    
    with torch.no_grad():
        origin_model_metric = eval_model(model)
    origin_nparameters = obtain_num_parameters(model)
    
    

    #added by @ygzhu 2020/08/26
    #test the pruned model and get the metric
    
    light_model_name = os.path.join("Tasks", proj_name, "light_model")
    cfg_file_name = opt.cfg.replace('/', f'/prune_{percent}_')
    cfg_file_name = cfg_file_name.split("/")[2]
    pruned_cfg_name = os.path.join(light_model_name,cfg_file_name)
    print("*************************************")

    print(pruned_cfg_name)
    #Tasks/yolov3_mobilenet_car/light_model/yolov3_mobilenet_regular_pruning_0.6percent.weights'
    #yolov3_mobilenet_regular_pruning_0.6percent.weights
    #yolov3_mobilenet_car_regular_pruning_0.6percent.weights
    weights_name = 'yolov3_mobilenet_car_regular_pruning_' + str(percent) + 'percent.weights'
    #weights_name = "last.pt"
    prune_weights = os.path.join(light_model_name, weights_name)
    print("*************************************")
    print(prune_weights)
    print("*************************************")

    prune_model = Darknet(pruned_cfg_name).to(device)


    if prune_weights:
        if prune_weights.endswith(".pt"):
            prune_model.load_state_dict(torch.load(prune_weights, map_location=device)['model'])
        else:
            _ = load_darknet_weights(prune_model, prune_weights)
    
    
    with torch.no_grad():
        pruned_model_metric = eval_model(prune_model)
    pruned_nparameters = obtain_num_parameters(prune_model)
    

    #added by @ygzhu 2020/08/26
    #get the inference time of original model and pruned model with random input

    random_input = torch.rand((16, 3, 416, 416)).to(device)

    origin_forward_time, origin_output = obtain_avg_forward_time(random_input, model)
    pruned_forward_time, pruned_output = obtain_avg_forward_time(random_input, prune_model)

    metric_table = [
        ["Metric", "Before", "After"],
        ["mAP", f'{origin_model_metric[1].mean():.6f}', f'{pruned_model_metric[1].mean():.6f}'],
        ["Parameters", f"{origin_nparameters}", f"{pruned_nparameters}"],
        ["Inference", f'{origin_forward_time:.4f}', f'{pruned_forward_time:.4f}']
    ]
    print(metric_table)
    print(type(metric_table))
    print(AsciiTable(metric_table).table)
    store_compare = os.path.join("Tasks", proj_name, "model_before_after_finetune.txt")
    with open(store_compare, "w") as prune_result:
        for para_result in metric_table:
            for param_i in range(3):
                prune_result.write(para_result[param_i])
                prune_result.write("\t")
            prune_result.write("\n")
    prune_result.close()

if __name__ == '__main__':
	compare("yolov3_mobilenet_car","prune_cfg.cfg")