# -*- coding: utf-8 -*-
import argparse

import torch.distributed as dist
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter

import test  # import test.py to get mAP after each epoch
from net_def import *
from utils.datasets import *
from utils.utils import *
from utils.prune_utils import *


import os
import shutil
import configparser
from functools import partial

import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])


def get_dataset(dataset_name, batch_size=100):
    # key: trainset, testset, trainloader, testloader

    assert dataset_name in ['cifar10', ]

    data_dict = parse_data_cfg(data)
    train_path = data_dict['train']
    test_path = data_dict['valid']

    dataset = LoadImagesAndLabels(train_path, img_size, batch_size,
                                  augment=True,
                                  hyp=hyp,  # augmentation hyperparameters
                                  rect=opt.rect,  # rectangular training
                                  cache_images=opt.cache_images,
                                  single_cls=opt.single_cls)

    batch_size = min(batch_size, len(dataset))
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    dataloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             num_workers=nw,
                                             shuffle=not opt.rect,  # Shuffle=True unless rectangular training is used
                                             pin_memory=True,
                                             collate_fn=dataset.collate_fn)

    # Testloader
    testloader = torch.utils.data.DataLoader(LoadImagesAndLabels(test_path, imgsz_test, batch_size,
                                                                 hyp=hyp,
                                                                 rect=True,
                                                                 cache_images=opt.cache_images,
                                                                 single_cls=opt.single_cls),
                                             batch_size=batch_size,
                                             num_workers=nw,
                                             pin_memory=True,
                                             collate_fn=dataset.collate_fn)

    return dataset, dataloader, testloader


def model_train(cfg_path, task_folder, model_type):
    '''

    :param cfg_path: Tasks/task_folder/distill.cfg
    :param task_folder: Tasks/task_folder
    :param model_type: heavy / light
    :return:
    '''

    log_txt_path = os.path.join(task_folder, '{}_model/log.txt'.format(model_type))

    cf = configparser.ConfigParser()
    cf.read(cfg_path)
    # parse the train cfg
    epoch = int(cf.get('Train', 'epoch'))
    batch_size = int(cf.get('Train', 'batchsize'))
    dataset_name = cf.get('Train', 'dataset')

    # get dataset
    trainset, testset, trainloader, testloader = get_dataset(dataset_name, batch_size)
    steps_per_epoch = len(trainset) // batch_size

    # build network
    network_type = cf.get('Model', model_type + '_model')
    network = get_network(network_type)()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # load ImageNet pre-train model
    pretrain_path = os.path.join('Model', '{}.pth'.format(network_type))
    if os.path.exists(pretrain_path):
        print('loading pretrained model from', pretrain_path)
        network.load_state_dict(torch.load(pretrain_path))

    # build loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(network.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

    device = torch.device(device)
    network.to(device)

    for epoch in range(epoch):

        if epoch >= 100: optimizer = optim.SGD(network.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
        if epoch >= 150: optimizer = optim.SGD(network.parameters(), lr=0.0001, momentum=0.9, weight_decay=5e-4)

        for i, data in enumerate(
                torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                            shuffle=True, num_workers=2), 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = network(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            if i % 50 == 0:
                network.eval()

                # test
                correct = 0
                total = 0
                with torch.no_grad():
                    for data in testloader:
                        images, labels = data
                        images, labels = images.to(device), labels.to(device)
                        outputs = network(images)
                        _, predicted = torch.max(outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                # don't forget this line.
                network.train()

                accuracy = correct / total
                with open(log_txt_path, 'a+') as target:
                    target.write("{:>8d}\t{:.5f}\n".format(i + epoch * steps_per_epoch, accuracy))
                print('epoch: {:>8d} || step: {:>4d} || loss: {:3.6f} || accuracy: {:3.6f} ||'.
                      format(epoch, i, loss, accuracy))

    # save model
    save_pth_path = os.path.join(task_folder, '{}_model/{}.pth'.format(model_type, network_type))
    torch.save(network.state_dict(), save_pth_path)


def model_test(cfg_path, task_folder, model_type):
    '''

    :param cfg_path: Tasks/task_folder/distill.cfg
    :param task_folder: Tasks/task_folder
    :param model_type: heavy / light
    :return:
    '''

    cf = configparser.ConfigParser()
    cf.read(cfg_path)
    dataset_name = cf.get('Train', 'dataset')

    # get dataset
    trainset, testset, trainloader, testloader = get_dataset(dataset_name, batch_size=128)

    # build network
    network_type = cf.get('Model', '{}_model'.format('light' if model_type == 'distill' else model_type))
    network = get_network(network_type)()

    # load the trained model
    save_pth_path = os.path.join(task_folder,
                                 '{}_model/{}.pth'.format('light' if model_type == 'distill' else model_type,
                                                          network_type))
    assert os.path.exists(save_pth_path)
    print('loading pretrained model from', save_pth_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    network.load_state_dict(torch.load(save_pth_path))

    device = torch.device(device)
    network.to(device)

    # test
    network.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = network(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print('accuracy: {:.4f}'.format(accuracy))

    # Find total parameters and trainable parameters
    total_params = sum(p.numel() for p in network.parameters())
    total_params = total_params / 1024 / 1024
    print('total_params: {:.4f} M'.format(total_params))

    model_size = os.path.getsize(save_pth_path)
    model_size = model_size / 1024 / 1024
    print('model size: {:.4f} MB'.format(model_size))

    return total_params, model_size, accuracy


def model_distill(cfg_path, task_folder):
    '''

    :param cfg_path: Tasks/task_folder/distill.cfg
    :param task_folder: Tasks/task_folder
    :param model_type: heavy / light
    :return:
    '''

    gs = 64  # (pixels) grid size
    assert math.fmod(imgsz_min, gs) == 0, '--img-size %g must be a %g-multiple' % (imgsz_min, gs)
    opt.multi_scale |= imgsz_min != imgsz_max  # multi if different (min, max)
    if opt.multi_scale:
        if imgsz_min == imgsz_max:
            imgsz_min //= 1.5
            imgsz_max //= 0.667
        grid_min, grid_max = imgsz_min // gs, imgsz_max // gs
        imgsz_min, imgsz_max = int(grid_min * gs), int(grid_max * gs)
    img_size = imgsz_max  # initialize with max size

    # Configure run
    init_seeds()
    data_dict = parse_data_cfg(data)
    train_path = data_dict['train']
    test_path = data_dict['valid']
    nc = 1 if opt.single_cls else int(data_dict['classes'])  # number of classes
    hyp['cls'] *= nc / 80  # update coco-tuned hyp['cls'] to current dataset

    # Remove previous results
    for f in glob.glob('*_batch*.jpg') + glob.glob(results_file):
        os.remove(f)



    log_txt_path = os.path.join(task_folder, 'distill_model/log.txt')

    cf = configparser.ConfigParser()
    cf.read(cfg_path)
    # parse the train cfg
    epoch = int(cf.get('Distill', 'epoch'))
    batch_size = int(cf.get('Distill', 'batchsize'))
    dataset_name = cf.get('Distill', 'dataset')

    # get dataset
    dataset, dataloader, testloader = get_dataset(dataset_name, batch_size)
    steps_per_epoch = len(trainset) // batch_size

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # build teacher network
    t_network_type = cf.get('Model', 'heavy_model')
    t_model = Darknet(t_network_type)

    # load pre-train teacher model
    t_weights = cf.get('Distill', 'teacher_weights')
    if t_weights.endswith('.pt'):
        t_model.load_state_dict(torch.load(t_weights, map_location=device)['model'])
    elif t_weights.endswith('.weights'):
        load_darknet_weights(t_model, t_weights)
    else:
        raise Exception('pls provide proper teacher weights for knowledge distillation')

    # build student network
    s_network_type = cf.get('Model', 'light_model')
    model = Darknet(s_network_type, quantized=opt.quantized, qlayers=opt.qlayers).to(device)

    # load ImageNet pre-train student model
    weights = cf.get('Distill', 'student_weights')
    if weights.endswith('.pt'):
        model.load_state_dict(torch.load(weights, map_location=device)['model'])
    elif weights.endswith('.weights'):
        load_darknet_weights(model, weights)
    else:
        raise Exception('pls provide proper teacher weights for knowledge distillation')

    # build loss and optimizer
    device = torch.device(device)
    t_model.to(device)
    model.to(device)

    best_acc = -1

    pg0, pg1, pg2 = [], [], []  # optimizer parameter groups
    for k, v in dict(model.named_parameters()).items():
        if '.bias' in k:
            pg2 += [v]  # biases
        elif 'Conv2d.weight' in k:
            pg1 += [v]  # apply weight_decay
        else:
            pg0 += [v]  # all else

    if opt.adam:
        # hyp['lr0'] *= 0.1  # reduce lr (i.e. SGD=5E-3, Adam=5E-4)
        optimizer = optim.Adam(pg0, lr=hyp['lr0'])
        # optimizer = AdaBound(pg0, lr=hyp['lr0'], final_lr=0.1)
    else:
        optimizer = optim.SGD(pg0, lr=hyp['lr0'], momentum=hyp['momentum'], nesterov=True)
    optimizer.add_param_group({'params': pg1, 'weight_decay': hyp['weight_decay']})  # add pg1 with weight_decay
    optimizer.add_param_group({'params': pg2})  # add pg2 (biases)
    print('Optimizer groups: %g .bias, %g Conv2d.weight, %g other' % (len(pg2), len(pg1), len(pg0)))
    del pg0, pg1, pg2

    batch_size = min(batch_size, len(dataset))
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
                                             collate_fn=dataset.collate_fn)
    for idx in prune_idx:
        if hasattr(model, 'module'):
            bn_weights = gather_bn_weights(model.module.module_list, [idx])
        else:
            bn_weights = gather_bn_weights(model.module_list, [idx])
        tb_writer.add_histogram('before_train_perlayer_bn_weights/hist', bn_weights.numpy(), idx, bins='doane')
    # Model parameters
    model.nc = nc  # attach number of classes to model
    model.hyp = hyp  # attach hyperparameters to model
    model.gr = 1.0  # giou loss ratio (obj_loss = 1.0 or giou)
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device)  # attach class weights

    # Model EMA
    if opt.ema:
        ema = torch_utils.ModelEMA(model)

    # Start training
    nb = len(dataloader)  # number of batches
    n_burn = max(3 * nb, 500)  # burn-in iterations, max(3 epochs, 500 iterations)
    maps = np.zeros(nc)  # mAP per class
    # torch.autograd.set_detect_anomaly(True)
    results = (0, 0, 0, 0, 0, 0, 0)  # 'P', 'R', 'mAP', 'F1', 'val GIoU', 'val Objectness', 'val Classification'
    t0 = time.time()
    print('Image sizes %g - %g train, %g test' % (imgsz_min, imgsz_max, imgsz_test))
    print('Using %g dataloader workers' % nw)
    print('Starting training for %g epochs...' % epochs)
    for epoch in range(start_epoch, epochs):  # epoch ------------------------------------------------------------------
        model.train()

        # Update image weights (optional)
        if dataset.image_weights:
            w = model.class_weights.cpu().numpy() * (1 - maps) ** 2  # class weights
            image_weights = labels_to_image_weights(dataset.labels, nc=nc, class_weights=w)
            dataset.indices = random.choices(range(dataset.n), weights=image_weights, k=dataset.n)  # rand weighted idx

        mloss = torch.zeros(4).to(device)  # mean losses
        print(('\n' + '%10s' * 8) % ('Epoch', 'gpu_mem', 'GIoU', 'obj', 'cls', 'total', 'targets', 'img_size'))
        pbar = tqdm(enumerate(dataloader), total=nb)  # progress bar
        for i, (imgs, targets, paths, _) in pbar:  # batch -------------------------------------------------------------
            ni = i + nb * epoch  # number integrated batches (since train start)
            imgs = imgs.to(device).float() / 255.0  # uint8 to float32, 0 - 255 to 0.0 - 1.0
            targets = targets.to(device)

            # Burn-in
            if ni <= n_burn:
                xi = [0, n_burn]  # x interp
                model.gr = np.interp(ni, xi, [0.0, 1.0])  # giou loss ratio (obj_loss = 1.0 or giou)
                accumulate = max(1, np.interp(ni, xi, [1, 64 / batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    # bias lr falls from 0.1 to lr0, all other lrs rise from 0.0 to lr0
                    x['lr'] = np.interp(ni, xi, [0.1 if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
                    x['weight_decay'] = np.interp(ni, xi, [0.0, hyp['weight_decay'] if j == 1 else 0.0])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [0.9, hyp['momentum']])

            # Multi-Scale
            if opt.multi_scale:
                if ni / accumulate % 1 == 0:  #  adjust img_size (67% - 150%) every 1 batch
                    img_size = random.randrange(grid_min, grid_max + 1) * gs
                sf = img_size / max(imgs.shape[2:])  # scale factor
                if sf != 1:
                    ns = [math.ceil(x * sf / gs) * gs for x in imgs.shape[2:]]  # new shape (stretched to 32-multiple)
                    imgs = F.interpolate(imgs, size=ns, mode='bilinear', align_corners=False)

            # Forward
            pred, feature_s = model(imgs)

            # Loss
            loss, loss_items = compute_loss(pred, targets, model)
            if not torch.isfinite(loss):
                print('WARNING: non-finite loss, ending training ', loss_items)
                return results

            soft_target = 0
            reg_ratio = 0  # 表示有多少target的回归是不如老师的，这时学生会跟gt再学习
            if t_cfg:
                if mixed_precision:
                    with torch.no_grad():
                        output_t, feature_t = t_model(imgs)
                else:
                    _, output_t, feature_t = t_model(imgs)
                if opt.KDstr == 1:
                    soft_target = compute_lost_KD(pred, output_t, model.nc, imgs.size(0))
                elif opt.KDstr == 2:
                    soft_target, reg_ratio = compute_lost_KD2(model, targets, pred, output_t)
                elif opt.KDstr == 3:
                    soft_target = compute_lost_KD3(model, targets, pred, output_t)
                elif opt.KDstr == 4:
                    soft_target = compute_lost_KD4(model, targets, pred, output_t, feature_s, feature_t, imgs.size(0))
                elif opt.KDstr == 5:
                    soft_target = compute_lost_KD5(model, targets, pred, output_t, feature_s, feature_t, imgs.size(0))
                elif opt.KDstr == 6:
                    soft_target = compute_lost_KD6(model, targets, pred, output_t, feature_s, feature_t, imgs.size(0),
                                                   img_size)
                elif opt.KDstr == 7:
                    soft_target = compute_lost_KD7(model, targets, pred, output_t, imgs.size(0))
                else:
                    print("please select KD strategy!")
                loss += soft_target

            # Backward
            loss *= batch_size / 64  # scale loss
            if mixed_precision:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()

            # Optimize
            if ni % accumulate == 0:
                optimizer.step()
                optimizer.zero_grad()
                if opt.ema:
                    ema.update(model)

            # Print
            mloss = (mloss * i + loss_items) / (i + 1)  # update mean losses
            mem = '%.3gG' % (torch.cuda.memory_cached() / 1E9 if torch.cuda.is_available() else 0)  # (GB)
            s = ('%10s' * 2 + '%10.3g' * 6) % ('%g/%g' % (epoch, epochs - 1), mem, *mloss, len(targets), img_size)
            pbar.set_description(s)

            # end batch ------------------------------------------------------------------------------------------------

        # Update scheduler
        scheduler.step()

        # Process epoch results
        if opt.ema:
            ema.update_attr(model)
        final_epoch = epoch + 1 == epochs
        if not opt.notest or final_epoch:  # Calculate mAP
            is_coco = any([x in data for x in ['coco.data', 'coco2014.data', 'coco2017.data']]) and model.nc == 80
            results, maps = test.test(cfg,
                                      data,
                                      batch_size=batch_size,
                                      imgsz=imgsz_test,
                                      model=ema.ema if opt.ema else model,
                                      save_json=final_epoch and is_coco,
                                      single_cls=opt.single_cls,
                                      dataloader=testloader,
                                      multi_label=ni > n_burn, )

        # Write
        with open(results_file, 'a') as f:
            f.write(s + '%10.3g' * 7 % results + '\n')  # P, R, mAP, F1, test_losses=(GIoU, obj, cls)
        if len(opt.name) and opt.bucket:
            os.system('gsutil cp results.txt gs://%s/results/results%s.txt' % (opt.bucket, opt.name))

        # Tensorboard
        if tb_writer:
            tags = ['train/giou_loss', 'train/obj_loss', 'train/cls_loss',
                    'metrics/precision', 'metrics/recall', 'metrics/mAP_0.5', 'metrics/F1',
                    'val/giou_loss', 'val/obj_loss', 'val/cls_loss']
            for x, tag in zip(list(mloss[:-1]) + list(results), tags):
                tb_writer.add_scalar(tag, x, epoch)
            if hasattr(model, 'module'):
                bn_weights = gather_bn_weights(model.module.module_list, [idx])
            else:
                bn_weights = gather_bn_weights(model.module_list, [idx])
            tb_writer.add_histogram('bn_weights/hist', bn_weights.numpy(), epoch, bins='doane')

        # Update best mAP
        fi = fitness(np.array(results).reshape(1, -1))  # fitness_i = weighted combination of [P, R, mAP, F1]
        if fi > best_fitness:
            best_fitness = fi

        # Save model
        save = (not opt.nosave) or (final_epoch and not opt.evolve)
        if opt.ema:
            if hasattr(model, 'module'):
                model_temp = ema.ema.module.state_dict()
            else:
                model_temp = ema.ema.state_dict()
        else:
            if hasattr(model, 'module'):
                model_temp = model.module.state_dict()
            else:
                model_temp = model.state_dict()
        if save:
            with open(results_file, 'r') as f:  # create checkpoint
                chkpt = {'epoch': epoch,
                         'best_fitness': best_fitness,
                         'training_results': f.read(),
                         'model': model_temp,
                         'optimizer': None if final_epoch else optimizer.state_dict()}

            # Save last, best and delete
            torch.save(chkpt, last)
            if (best_fitness == fi) and not final_epoch:
                torch.save(chkpt, best)
            del chkpt













    for epoch in range(epoch):
        alpha = 0.95

        for i, data in enumerate(
                torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                            shuffle=True, num_workers=0), 0):

            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            soft_target = teacher_network(inputs)

            optimizer.zero_grad()

            outputs = stud_network(inputs)

            loss1 = criterion(outputs, labels)

            T = 2
            outputs_S = F.log_softmax(outputs / T, dim=1)
            outputs_T = F.softmax(soft_target / T, dim=1)

            loss2 = criterion2(outputs_S, outputs_T) * T * T

            loss = loss1 * (1 - alpha) + loss2 * alpha

            loss.backward()
            optimizer.step()

            # test and log
            if i % 50 == 0:
                stud_network.eval()

                # test
                correct = 0
                total = 0
                with torch.no_grad():
                    for data in testloader:
                        images, labels = data
                        images, labels = images.to(device), labels.to(device)
                        outputs = stud_network(images)
                        _, predicted = torch.max(outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                # don't forget this line.
                stud_network.train()

                accuracy = correct / total
                best_acc = max(best_acc, accuracy)
                with open(log_txt_path, 'a+') as target:
                    target.write("{:>8d}\t{:.5f}\n".format(i + epoch * steps_per_epoch, accuracy))
                print('epoch: {:>8d} || step: {:>4d} || loss: {:3.6f} || accuracy: {:3.6f} ||'.
                      format(epoch, i, loss, accuracy))

    # save model
    save_pth_path = os.path.join(task_folder, 'distill_model/{}.pth'.format(stu_network_type))
    torch.save(stud_network.state_dict(), save_pth_path)
    return best_acc
