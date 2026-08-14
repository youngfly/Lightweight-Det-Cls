# -*- coding: utf-8 -*-
# @Time : 2020/7/20 22:01
# @Author : xutao
# @File : run.py
# @Project : Interface

import os
import json
from flask import Flask
from flask_cors import CORS
from flask import request
from flask import jsonify

from Server.Algorithms import TaskStates
from Server.getServerIP import get_host_ip
from Server.utils import make_folder
from distill import Distillator

app = Flask(__name__)
CORS(app)


@app.route('/lighten_classify_distill/upload_cfg/', methods=['POST'])
def save_cfg():
    local_cache_cfg_path = 'cache/user.cfg'
    if request.method == 'POST':
        request.get_data()
        f = request.files['file']
        f.save(local_cache_cfg_path)
        print('save file', f.filename)

        if distiller is not None:
            distiller.upload_cfg()

        return jsonify('file saved.')


@app.route('/lighten_classify_distill/check_task_name/', methods=['POST'])
def check_task():
    global distiller

    if request.method == 'POST':
        req_data = request.get_data()
        jsondict = json.loads(req_data)
        task_name = jsondict['task_name']
        task_folder = os.path.join('Tasks', str(hash(task_name)))

        task_exists = os.path.exists(task_folder)

        if not task_exists:
            # creat task
            distiller = Distillator(task_name, 'distill_cfg.cfg')

        return jsonify({'exists': task_exists})


@app.route('/lighten_classify_distill/', methods=['GET', 'POST'])
def home_page():
    global distiller

    if request.method == 'POST':
        dada = request.get_data().decode()
        jsondict = json.loads(dada)
        print(jsondict)

        if distiller.get_thread_state() == TaskStates.NONE:
            distiller.distillation()
            return jsonify({'state': distiller.get_thread_state(), 'info': ''})
        else:
            return jsonify({'state': distiller.get_thread_state()})

    elif request.method == 'GET':
        if distiller is None:
            return jsonify({'task_state': TaskStates.NONE})

        m_info = distiller.get_model_info()
        json_info = jsonify(m_info)
        print(json_info)

        return json_info


@app.route('/', methods=['GET'])
def hello():
    return '<h1> lighten_classify_distill </h1>'


if __name__ == '__main__':
    # init IO
    make_folder('Tasks')
    make_folder('cache')

    # init task
    distiller = None

    # start server
    app.run(host=get_host_ip(), port='8080')
