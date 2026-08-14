import tensorflow as tf
from tensorflow import keras
import configparser
from tensorflow.keras.optimizers import Adam


def load_model(model_path):
    return keras.models.load_model(model_path)


def dataset(name):
    if name == 'cifar10':
        cifar10 = keras.datasets.cifar10
        num_classes = 10
        (train_images, train_labels), (test_images, test_labels) = cifar10.load_data()
    if name == 'mnist':
        mnist = keras.datasets.mnist
        num_classes = 10
        (train_images, train_labels), (test_images, test_labels) = mnist.load_data()
    train_images = train_images / 255.0
    test_images = test_images / 255.0
    print('Pixels are normalized')
    return train_images, train_labels, test_images, test_labels


def lr_schedule(epoch):
    """Learning Rate Schedule

    Learning rate is scheduled to be reduced after 80, 120, 160, 180 epochs.
    Called automatically every epoch as part of callbacks during training.

    # Arguments
        epoch (int): The number of epochs

    # Returns
        lr (float32): learning rate
    """
    lr = 1e-3
    if epoch > 180:
        lr *= 0.5e-3
    elif epoch > 160:
        lr *= 1e-3
    elif epoch > 120:
        lr *= 1e-2
    elif epoch > 80:
        lr *= 1e-1
    print('Learning rate: ', lr)
    return lr


def build_model(model_path, save_path, cfg_path):
    cf = configparser.ConfigParser()
    cf.read(cfg_path)

    print('load the model from:', model_path)
    model = load_model(model_path)
    print('finetune model')
    train_images, train_labels, test_images, test_labels = dataset(cf.get('Train', 'dataset'))
    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    # model.compile(loss='categorical_crossentropy',
    #               optimizer=Adam(lr=lr_schedule(0)),
    #               metrics=['accuracy'])
    # Train the digit classification model
    model.fit(train_images, train_labels, epochs=int(cf.get('Train', 'epoch')),
              batch_size=int(cf.get('Train', 'batchsize')))
    # model.summary()
    # Evaluate the model using all images in the test dataset.
    test_loss, test_acc = model.evaluate(test_images, test_labels)
    print('Test accuracy:', test_acc)
    # save keras model
    keras.models.save_model(model, save_path)
