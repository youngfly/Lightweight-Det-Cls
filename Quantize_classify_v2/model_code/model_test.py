import tensorflow as tf
from tensorflow import keras
import numpy as np


def heavy_model_test(model_path, test_images, test_labels):
    print("Start test heavy model.")
    model = keras.models.load_model(model_path)
    test_loss, test_acc = model.evaluate(test_images, test_labels)
    print("Finish test heavy model.")
    return test_acc


def light_model_test(tflite_model_path, test_images, test_labels):
    print("Start test light model.")
    # Initialize TFLite interpreter using the model.
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)  # model_content=tflite_model
    interpreter.allocate_tensors()
    input_tensor_index = interpreter.get_input_details()[0]["index"]
    output = interpreter.tensor(interpreter.get_output_details()[0]["index"])
    # Run predictions on every image in the "test" dataset.
    prediction_digits = []
    # i = 0
    for test_image in test_images:
        # i += 1
        # if i % 100 == 0:
        #     print('test image nums:', i)
        # Pre-processing: add batch dimension and convert to float32 to match with
        # the model's input data format.
        test_image = np.expand_dims(test_image, axis=0).astype(np.float32)
        interpreter.set_tensor(input_tensor_index, test_image)
        # Run inference.
        interpreter.invoke()
        # Post-processing: remove batch dimension and find the digit with highest
        # probability.
        digit = np.argmax(output()[0])
        prediction_digits.append(digit)

    # Compare prediction results with ground truth labels to calculate accuracy.
    accurate_count = 0
    for index in range(len(prediction_digits)):
        if prediction_digits[index] == test_labels[index]:
            accurate_count += 1
    accuracy = accurate_count * 1.0 / len(prediction_digits)
    print("Finish test light model.")
    print('acc:', accuracy)

    return accuracy
