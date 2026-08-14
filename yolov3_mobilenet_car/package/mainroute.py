from __future__ import absolute_import, division, print_function
from flask import Flask, request, jsonify
from flask_cors import CORS

import numpy as np
import sys
from PIL import Image
from model.logic.CarDetection import CarDetection
import Config
from Config import app
from model.logic.util import obj_to_det_xml, parse_input_xml, det_res_to_json
from getServiseIP import get_host_ip
from model.logic.get_cfg import get_cfg
import json
import os
import signal
import threading
import time


# app = Flask(__name__)
# CORS(app)
car_det = None

# t = threading.Thread(target=exit_sys)

@app.route('/Start_Server', methods=['GET', 'POST'])
def Sart_Server():
    global car_det
    if request.method == 'POST':
        data1 = request.get_data().decode()
        print(data1)
        jsondict = json.loads(data1)
        print(jsondict)

        # package model
        input_path = jsondict['inputxml']
        input_img_path, out_xml_path , out_json_path, out_clip_folder = parse_input_xml(input_path)


        # with CarDetection() as car_det:
        # src_img = np.array(Image.open(input_img_path).resize((Config.CAMERA_IMG_WIDTH, Config.CAMERA_IMG_HEIGHT)))
        # car_det.det_img(src_img)

        # src_img = np.array(Image.open(input_img_path).resize((cfg.INPUT.IMAGE_SIZE, cfg.INPUT.IMAGE_SIZE)))
        src_img = np.array(Image.open(input_img_path))
        car_det.det_img(cfg, input_img_path)
        car_det.convert_to_origin_pts((src_img.shape[1], src_img.shape[0]), (300, 300))

        obj_to_det_xml(car_det.res_objs, out_xml_path)
            # det_res_to_json(input_img_path, car_det.res_objs, out_json_path)
        det_res_to_json(input_img_path, car_det.res_objs, out_json_path)
            # if vis_result:
        back = input_img_path[-4:]
        format_str = {'.jpg': 'JPEG', '.png': 'PNG'}[back]
        car_det.res_to_clip_imgs(src_img, out_clip_folder)
        car_det.res_to_img(src_img, out_xml_path.replace('.xml', '_r' + back), format_str)
        return jsonify('state', 'finish.')

# @app.route('/Stop_Server', methods=['GET', 'POST'])
# def Stop_Server():
#     if request.method == 'POST':
#         data1 = request.get_data().decode()
#         print(data1)
#         jsondict = json.loads(data1)
#         print(jsondict)
#         ex = jsondict['stop']
#         os.kill(os.getpid(), signal.SIGKILL)
#
#         # t.start()
#
#         # return jsonify('state', 'finish.')

@app.route('/Stop_Server', methods=['GET', 'POST'])
def Stop_Server():
    t = threading.Thread(target=kill)
    t.start()
    return jsonify('ok')


def kill():
    pid = os.getpid()
    print(pid)
    os.system('kill {}'.format(pid))


if __name__ == '__main__':
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = parent_dir + '/prune_cfg.cfg'
    cfg = get_cfg(cfg_path)
    model_path = 'model/weights/last.weights'

    car_det = CarDetection()

    car_det.create_network(cfg, model_path, distributed=False)
    # car_det.create_network()

    app.run(host=get_host_ip(), port='6006', debug=False)
    # app.run(host='192.168.3.92', port='12758', debug=False)