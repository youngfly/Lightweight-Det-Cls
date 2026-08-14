# -*- coding: utf-8 -*-
# @Time : 2020/7/20 22:01
# @Author : xutao
# @File : run.py
# @Project : Interface

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import json
from flask import Flask
from flask_cors import CORS
from flask import request
from flask import jsonify
import requests

from Server.Algorithms import TaskStates
from Server.getServerIP import get_host_ip
from Server.utils import make_folder
from quantization import Quantizer, add_model_to_db

from config import app, query_task_url, SERVICE_PORT
#app = Flask(__name__)
CORS(app)


@app.route('/increment/upload_cfg/', methods=['POST'])
def save_cfg():
    local_cache_cfg_path = 'cache/user.cfg'
    if request.method == 'POST':
        request.get_data()
        f = request.files['file']
        f.save(local_cache_cfg_path)
        print('save file', f.filename)

        if quantize is not None:
            quantize.upload_cfg()

        return jsonify({'state': 'ok'})

@app.route('/increment/upload_model/', methods=['POST'])
def save_model():
    local_cache_cfg_path = 'cache/model.zip'
    if request.method == 'POST':
        request.get_data()
        f = request.files['file']
        f.save(local_cache_cfg_path)
        print('save file', f.filename)

        if quantize is not None:
            quantize.upload_model()

        return jsonify({'state': 'ok'})

@app.route('/increment/create_task/', methods=['POST'])
def create_task():
    global quantize

    if request.method == 'POST':
        req_data = request.get_data()
        jsondict = json.loads(req_data)
        task_name = jsondict['task_name']

        # creat task
        task_info = add_model_to_db(task_name)
        print(task_info)

        return jsonify({'task_info': task_info})

@app.route('/increment/start_task/', methods=['POST'])
def start_task():
    global quantize

    if request.method == 'POST':
        dada = request.get_data().decode()
        jsondict = json.loads(dada)
        print(jsondict)

        # create project instance
        task_id = jsondict['TaskID']
        task_name = jsondict['TaskName']
        if isinstance(task_id, str):
            task_id = eval(task_id)

        if quantize is not None:
            if quantize.get_thread_state() == TaskStates.RUNNING:
                return jsonify({'state': 'repeat'})

        quantize = Quantizer(task_name, 'quantize_cfg.cfg', task_id=task_id)

        if quantize.get_thread_state() == TaskStates.NONE or \
            quantize.get_thread_state() == TaskStates.ERROR:

            quantize.quantize()
            return jsonify({'state': quantize.get_thread_state(), 'info': ''})
        else:
            return jsonify({'state': quantize.get_thread_state()})

@app.route('/increment/get_task_info', methods=['GET'])
def get_task_info():
    global quantize

    if request.method == 'GET':

        q_task_id = request.args['task_id']
        task_info = {'task_id': eval(q_task_id)}

        if quantize is not None and \
            (task_info['task_id'] == quantize.task_id) and \
            (quantize.get_thread_state() == TaskStates.RUNNING or
             quantize.get_thread_state() == TaskStates.FINISH):
            model_info = quantize.get_model_info()
            json_info = jsonify(model_info)
            print(json_info)
            return json_info

        result = requests.get(query_task_url, params=task_info)
        js_dict = json.loads(result.content)
        if js_dict['info']['TaskInfo'] is None or js_dict['info']['TaskInfo'] == '':
            task_info_tmp = ''
        else:
            task_info_tmp = eval(js_dict['info']['TaskInfo'])

        model_info = {
            'task'            : ['Distillation', 'Prune', 'Quantization', 'Increment',
                'Basic'  # Basic for the task of the training of base model, such as training a ResNet101, SSD.
                ][3],
            'type'            : ['Classification', 'Detection'][0],
            'task_state'      : js_dict['info']['TaskState'],
            'gpu_a': 12,
            'gpu_b': 50,
            # 'task_info'       : eval(js_dict['info']['TaskInfo']) if js_dict['info']['TaskInfo'] is not None else '',
            'task_info'       : task_info_tmp,
            'task_name'       : js_dict['info']['TaskName'],
            'task_type'       : js_dict['info']['TaskType'],
            'model_name': js_dict['info']['ModelName'],
            'model_type': js_dict['info']['ModelType'],
            'compression_info': {
                    'heavy_model_parameter': js_dict['info']['HeavyModelParameter'],
                    'light_model_parameter': js_dict['info']['LightModelParameter'],

                    'heavy_model_size': js_dict['info']['HeavyModelSize'],
                    'light_model_size': js_dict['info']['LightModelSize'],

                    'heavy_model_accuracy': js_dict['info']['HeavyModelAccuracy'],
                    'light_model_accuracy': js_dict['info']['LightModelAccuracy'],
                },
            }

        json_info = jsonify(model_info)
        print(json_info)
        return json_info




@app.route('/increment/check_task_name/', methods=['POST'])
def check_task():
    global quantize

    if request.method == 'POST':
        req_data = request.get_data()
        jsondict = json.loads(req_data)
        task_name = jsondict['task_name']
        task_folder = os.path.join('Tasks', str(hash(task_name)))

        task_exists = os.path.exists(task_folder)

        if not task_exists:
            # creat task
            quantize = Quantizer(task_name, 'quantize_cfg.cfg')

        return jsonify({'exists': task_exists})


@app.route('/increment/', methods=['GET', 'POST'])
def home_page():
    global quantize

    if request.method == 'POST':
        dada = request.get_data().decode()
        jsondict = json.loads(dada)
        print(jsondict)

        if quantize.get_thread_state() == TaskStates.NONE:
            quantize.quantize()
            return jsonify({'state': quantize.get_thread_state(), 'info': ''})
        else:
            return jsonify({'state': quantize.get_thread_state()})

    elif request.method == 'GET':
        if quantize is None:
            return jsonify({'task_state': TaskStates.NONE})

        m_info = quantize.get_model_info()
        print('m_info:', m_info)
        json_info = jsonify(m_info)
        print(json_info)

        return json_info


@app.route('/', methods=['GET'])
def hello():
    return '<h1> lighten_classify_quantize </h1>'


if __name__ == '__main__':
    # init IO
    make_folder('Tasks')
    make_folder('cache')

    # init task
    quantize = None

    # start server
    app.run(host=get_host_ip(), port='8086')
