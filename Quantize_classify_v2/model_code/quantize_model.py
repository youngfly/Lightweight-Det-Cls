import tensorflow as tf
import configparser
import os

def quantize_model(cfg_path, task_name):
    print("Start quantize model.")
    cf = configparser.ConfigParser()
    cf.read(cfg_path)

    model_path = os.path.join('Tasks', task_name, 'heavy_model')
    save_path = os.path.join('Tasks', task_name, 'light_model', task_name+'.tflite')
    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
    tflite_float_model = converter.convert()
    float_model_size = len(tflite_float_model) / 1024
    # print('Float model size = %dKBs.' % float_model_size)   # 显示float模型大小
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_quantized_model = converter.convert()
    quantized_model_size = len(tflite_quantized_model) / 1024
    # print('Quantized model size = %dKBs,' % quantized_model_size)   # 显示量化模型大小
    # print('which is about %d%% of the float model size.'% (quantized_model_size * 100 / float_model_size))
    f = open(save_path, "wb")
    f.write(tflite_quantized_model)
    f.close()
    print("Finish quantize model.")

    return float_model_size, quantized_model_size
