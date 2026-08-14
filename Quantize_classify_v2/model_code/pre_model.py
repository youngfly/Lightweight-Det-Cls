import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Activation
from tensorflow.keras.layers import AveragePooling2D, Input, Flatten
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Model

from tensorflow.keras.applications import resnet
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.applications.vgg19 import VGG19


# Resnet_18
def resnet_layer(inputs,
                 num_filters=16,
                 kernel_size=3,
                 strides=1,
                 activation='relu',
                 batch_normalization=True,
                 conv_first=True):

    conv = Conv2D(num_filters,
                  kernel_size=kernel_size,
                  strides=strides,
                  padding='same',
                  kernel_initializer='he_normal',
                  kernel_regularizer=l2(1e-4))

    x = inputs
    if conv_first:
        x = conv(x)
        if batch_normalization:
            x = BatchNormalization()(x)
        if activation is not None:
            x = Activation(activation)(x)
    else:
        if batch_normalization:
            x = BatchNormalization()(x)
        if activation is not None:
            x = Activation(activation)(x)
        x = conv(x)
    return x


def resnet_v1(input_shape, depth, num_classes=10):
    # ResNet Version 1 Model builder [a]
    if (depth - 2) % 6 != 0:
        raise ValueError('depth should be 6n+2 (eg 20, 32, 44 in [a])')
    # Start model definition.
    num_filters = 16
    num_res_blocks = int((depth - 2) / 6)

    inputs = Input(shape=input_shape)
    x = resnet_layer(inputs=inputs)
    # Instantiate the stack of residual units
    for stack in range(3):
        for res_block in range(num_res_blocks):
            strides = 1
            if stack > 0 and res_block == 0:  # first layer but not first stack
                strides = 2  # downsample
            y = resnet_layer(inputs=x,
                             num_filters=num_filters,
                             strides=strides)
            y = resnet_layer(inputs=y,
                             num_filters=num_filters,
                             activation=None)
            if stack > 0 and res_block == 0:  # first layer but not first stack
                # linear projection residual shortcut connection to match
                # changed dims
                x = resnet_layer(inputs=x,
                                 num_filters=num_filters,
                                 kernel_size=1,
                                 strides=strides,
                                 activation=None,
                                 batch_normalization=False)
            x = keras.layers.add([x, y])
            x = Activation('relu')(x)
        num_filters *= 2

    # Add classifier on top.
    # v1 does not use BN after last shortcut connection-ReLU
    x = AveragePooling2D(pool_size=8)(x)
    y = Flatten()(x)
    outputs = Dense(num_classes,
                    activation='softmax',
                    kernel_initializer='he_normal')(y)

    # Instantiate model.
    model = Model(inputs=inputs, outputs=outputs)
    return model


def pre_model(name, input_shape, num_classes):
    if name == 'resnet18':
        model = resnet_v1(input_shape=input_shape, depth=20, num_classes=num_classes)  # resnet18
    elif name == 'resnet50':
        model = resnet.ResNet50(include_top=False, weights='imagenet', input_tensor=None, input_shape=input_shape,
                                pooling=None, classes=num_classes)  # resnet50
    elif name == 'resnet101':
        model = resnet.ResNet101(include_top=False, weights='imagenet', input_tensor=None, input_shape=input_shape,
                                 pooling=None, classes=num_classes)  # resnet101
    elif name == 'resnet152':
        model = resnet.ResNet152(include_top=False, weights='imagenet', input_tensor=None, input_shape=input_shape,
                                 pooling=None, classes=num_classes)  # resnet152
    elif name == 'vgg16':
        model = VGG16(include_top=False, weights='imagenet', input_tensor=None, input_shape=input_shape, pooling=None,
                      classes=num_classes)  # vgg16
    elif name == 'vgg19':
        model = VGG19(include_top=False, weights='imagenet', input_tensor=None, input_shape=input_shape, pooling=None,
                      classes=num_classes)  # vgg19
    return model


input_shape = (32, 32, 3)
num_classes = 10
name_list = [
             'resnet18',
             'resnet50',
             'resnet101',
             # 'resnet152',
             'vgg16',
             # 'vgg19'
             ]
for name in name_list:
    print(name)
    model = pre_model(name, input_shape, num_classes)
    saved_model_path = os.path.join('Model', name)
    keras.models.save_model(model, saved_model_path)

