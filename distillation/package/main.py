from __future__ import absolute_import, division, print_function

import numpy as np
import sys
from PIL import Image
from model.logic.CarDetection import CarDetection
import torch

import Config
from model.logic.util import obj_to_det_xml, parse_input_xml
import argparse
from model.logic.param import param


if __name__ == '__main__':
    opt = param()

    assert len(sys.argv) > 1, '`input_path` is missing.'

	# input_path = ''
    vis_result = False

    if len(sys.argv) == 2:
        input_path = sys.argv[1]
        vis_result = False
    elif len(sys.argv) == 3:
        input_path = sys.argv[1]
        vis_result = sys.argv[2]

        print('xml =', input_path)
    img_path, xml_path = parse_input_xml(input_path)
    #xml_path = "./data/test.xml"
    with torch.no_grad():
        car_det = CarDetection(opt)
        car_det.create_network()
        #src_img = np.array(Image.open(img_path).resize((Config.CAMERA_IMG_WIDTH, Config.CAMERA_IMG_HEIGHT)))#car_det.det_img(src_img)
        src_img = np.array(Image.open(img_path))

        car_det.det_img(img_path)
        obj_to_det_xml(car_det.res_objs, xml_path)
        if vis_result:
            back = img_path[-4:]
            format_str = {'.jpg': 'JPEG', '.png': 'PNG'}[back]
            car_det.res_to_img(src_img, xml_path.replace('.xml', '_r' + back), format_str)
