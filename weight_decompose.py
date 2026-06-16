"""
Defense via decomposing weight to discard the components related to the backdoor
"""

import torch.nn as nn
import torch
import sys
import os
import yaml
import numpy as np
import json
import csv
import time
import copy
import random
import math
from torch.utils.data import DataLoader, RandomSampler

sys.path.append('../')
from global_param import *

os.chdir(global_path)
from defense.base import defense
from models.get_model import get_model
from utils.dataset_wrapper import dataset_wrapper_with_transform
from utils.train_test_epoch_acc_loss import test_given_model_dataloader, train_given_model_dataloader
from utils.args_check import get_lr_scheduler, get_optimizer
from utils.path_check import path_check
from utils.defense_utils.wd_utils import *


def drop_max_singular(tensor, drop_num=1):
    if len(tensor.shape) < 2:
        return
    U, S, V = torch.svd(tensor)
    if S.shape[-1] <= 1:
        # The matrix has rank one and cannot remove the largest singular value component
        return
    else:
        for i in range(drop_num):
            S[..., i] = 0
        return torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)

def drop_min_singular(tensor):
    if len(tensor.shape) < 2:
        return
    U, S, V = torch.svd(tensor)
    if S.shape[-1] <= 1:
        # The matrix has rank one and cannot remove the largest singular value component
        return
    else:
        S[..., -1] = 0
        return torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)

def drop_two_min_singular(tensor):
    if len(tensor.shape) < 2:
        return
    U, S, V = torch.svd(tensor)
    if S.shape[-1] <= 1:
        # The matrix has rank one and cannot remove the largest singular value component
        return
    else:
        S[..., -1] = 0
        S[..., -2] = 0
        return torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)

def drop_only_max_singular(tensor):
    if len(tensor.shape) < 2:
        return
    U, S, V = torch.svd(tensor)
    if S.shape[-1] <= 1:
        # The matrix has rank one and cannot remove the largest singular value component
        return
    else:
        length = S.shape[-1]
        for i in range(-1, int(-length/2), -1):
            S[..., -i] = 0
        return torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)


def reshape_to_closest_2d(a):
    original_shape = a.shape
    total_elements = a.numel()

    a_dim = a.shape[0]

    b_dim = a.shape[1]
    c_dim = a.shape[2] * a.shape[3]

    reshaped = a.view(a_dim, b_dim , c_dim)

    return reshaped, original_shape

def restore_from_2d(reshaped_tensor, original_shape):
   
    return reshaped_tensor.view(original_shape)

def drop_max_singular_view(tensor, drop_num=1):
    if len(tensor.shape) < 2:
        return
    tensor_temp, original_shape = reshape_to_closest_2d(tensor)
    U, S, V = torch.svd(tensor_temp)
    if S.shape[-1] <= 1:
        # The matrix has rank one and cannot remove the largest singular value component
        return
    else:
        for i in range(drop_num):
            S[..., i] = 0
        print(tensor.shape)
        print(tensor_temp.shape)
        print(S.shape)
        tensor_temp = torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)
        return restore_from_2d(tensor_temp, original_shape)

def drop_max_singular_vector(tensor, drop_num=1):
    _, top_indices = torch.topk(tensor, k=drop_num)
    tensor_temp = copy.deepcopy(tensor)
    tensor_temp[top_indices] = 0
    return tensor_temp



# def analysis__singular_clean_sensitivity(tensor, model, clean_dataloader, decline_ratio):
#     base_acc =

class WD(defense):
    def __init__(self, attack_yaml_path, defense_yaml_path, save_folder_path):
        super(WD, self).__init__(attack_yaml_path)
        if self.args.defense_yaml_path is None:
            pass
        else:
            defense_yaml_path = self.args.defense_yaml_path
        with open(defense_yaml_path, 'r') as f:
            df_defaults = yaml.safe_load(f)
        self.args.__dict__.update({k: v for k, v in df_defaults.items() if v is not None and
                                   (k not in self.args.__dict__ or self.args.__dict__[k] is None)})

        # load backdoor data
        if self.args.defense_save_folder_path is None:
            pass
        else:
            save_folder_path = self.args.defense_save_folder_path
        self.save_folder = save_folder_path

        self.backdoor_prepare()
        path_check(self.save_folder)

        # Prepare the subset of clean train dataset
        self.clean_train_dataset_with_transform_subset = dataset_wrapper_with_transform(
            self.clean_train_dataset_wo_transform, self.clean_train_image_transform
        )
        if 'index' in self.args.__dict__ and self.args.index is not None:
            rand_idx = np.loadtxt(self.args.index, dtype=int)
        else:
            data_all_length = len(self.clean_train_dataset_wo_transform)
            rand_idx = random.sample(range(data_all_length), int(data_all_length * self.args.ratio))
            self.logger.info(
                f"get ran_idx for subset clean train dataset, length={len(rand_idx)}, ratio={self.args.ratio}")
            path_index = f"{self.save_folder}/index.txt"
            np.savetxt(path_index, rand_idx, fmt='%d')
        self.clean_train_dataset_with_transform_subset.subset(rand_idx)
        random_sampler = RandomSampler(data_source=self.clean_train_dataset_with_transform_subset, replacement=True,
                                       num_samples=self.args.print_every * self.args.batch_size)
        self.train_dataloader_subset = DataLoader(
            self.clean_train_dataset_with_transform_subset,
            batch_size=self.args.batch_size, shuffle=False, sampler=random_sampler)
        self.nb_repeat = int(np.ceil(self.args.nb_iter / self.args.print_every))
        self.logger.info(f"Load the subset of clean train dataset")

        # Prepare the test dataset
        self.bd_test_dataset_with_transform = dataset_wrapper_with_transform(
            self.bd_test_dataset_wo_transform,
            self.clean_test_image_transform)
        self.test_dataloader_ASR = DataLoader(self.bd_test_dataset_with_transform,
                                              batch_size=self.args.batch_size,
                                              shuffle=False)
        self.clean_test_dataset_with_transform = dataset_wrapper_with_transform(
            self.clean_test_dataset_wo_transform,
            self.clean_test_image_transform)
        self.test_dataloader_CA = DataLoader(self.clean_test_dataset_with_transform,
                                             batch_size=self.args.batch_size,
                                             shuffle=False)
        self.logger.info(f"Load the clean and backdoor test dataset")
        self.criterion = nn.CrossEntropyLoss().to(self.device)

        # Load mask model
        self.mask_model = get_mask_network(self.args.model, self.args,
                                           # linear_layer=SvdMaskLinear,)
                                           norm_layer=DctMaskBatchNorm2d,)
                                           # conv2d_layer=SvdMaskConv2d)
        load_non_matching_state_dict(self.mask_model, self.bd_model.state_dict())
        self.mask_model = self.mask_model.to(self.device)
        # self.criterion_l1 = GlobalL1Loss().to(self.device)
        # self.criterion_l1 = WeightedGlobalL1Loss(weight_strategy='exp', decay_rate=2, base_weight=1.0)
        self.criterion_l1 = WeightedGlobalL1Loss(weight_strategy='logistic', steepness=4, cutoff=1)
        self.logger.info("Load the mask model. The difference is all kinds of layers")

        # Prepare the optimizer of Mask model
        parameters = list(self.mask_model.named_parameters())
        self.mask_params = [v for n, v in parameters if "svd_mask" in n or 'dct_mask' in n]
        self.mask_optimizer = torch.optim.SGD(self.mask_params, lr=1e-2, momentum=0.9)
        self.mask_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.mask_optimizer,
                                                                            T_max=self.nb_repeat,
                                                                            eta_min=1e-3,
                                                                            last_epoch=-1)
        self.logger.info(f"Load the mask optimizer and lr_scheduler")

    def drop_max_singular_linear(self, tensor, drop_ratio=None, drop_num=None):
        if len(tensor.shape) < 2:
            return
        U, S, V = torch.svd(tensor)
        if S.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            if drop_ratio is None and drop_num is None:
                self.logger.info("Drop the max singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0] = 0
                self.logger.debug(f"After dropping S:{S}")
            elif drop_ratio is not None and drop_num is None:
                total_num_singular = S.shape[-1]
                drop_num = int(total_num_singular * drop_ratio)
                self.logger.info(f"Drop the max {drop_ratio} ratio singular, e.g. {drop_num} singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping S:{S}")
            elif drop_ratio is None and drop_num is not None:
                if drop_num > S.shape[-1]:
                    return
                self.logger.info(f"Drop the max {drop_num} singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping S:{S}")
            else:
                raise ValueError(f"drop_ratio and drop_num CANNOT be both None")
            return torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)

    def drop_max_singular_conv(self, tensor, drop_ratio=None, drop_num=None):
        if len(tensor.shape) < 4:
            return
        tensor_temp, original_shape = conv_kernel_merge(tensor)
        U, S, V = torch.svd(tensor_temp)
        original_S = copy.deepcopy(S)
        if S.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            if drop_ratio is None and drop_num is None:
                self.logger.info("Drop the max singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0] = 0
                self.logger.debug(f"After dropping S:{S}")
            elif drop_ratio is not None and drop_num is None:
                total_num_singular = S.shape[-1]
                drop_num = int(total_num_singular * drop_ratio)
                self.logger.info(f"Drop the max {drop_ratio} ratio singular, e.g. {drop_num} singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping S:{S}")
            elif drop_ratio is None and drop_num is not None:
                if drop_num > S.shape[-1]:
                    return
                self.logger.info(f"Drop the max {drop_num} singular")
                self.logger.debug(f"original S:{S}")
                S[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping S:{S}")
            else:
                raise ValueError(f"drop_ratio and drop_num CANNOT be both None")
            return restore_kernel_weight(torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT), original_shape)

    def drop_max_dct_coefficient_bn(self, tensor, drop_ratio=None, drop_num=None):
        if len(tensor.shape) != 1:
            return
        X = dct2(tensor)
        if X.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            if drop_ratio is None and drop_num is None:
                self.logger.info("Drop the max dct coefficient")
                self.logger.debug(f"original X:{X}")
                X[..., 0] = 0
                self.logger.debug(f"After dropping X:{X}")
            elif drop_ratio is not None and drop_num is None:
                total_num_singular = X.shape[-1]
                drop_num = int(total_num_singular * drop_ratio)
                self.logger.info(f"Drop the max {drop_ratio} ratio singular, e.g. {drop_num} singular")
                self.logger.debug(f"original X:{X}")
                X[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping X:{X}")
            elif drop_ratio is None and drop_num is not None:
                if drop_num > X.shape[-1]:
                    return
                self.logger.info(f"Drop the max {drop_num} singular")
                self.logger.debug(f"original X:{X}")
                X[..., 0:drop_num] = 0
                self.logger.debug(f"After dropping X:{X}")
            else:
                raise ValueError(f"drop_ratio and drop_num CANNOT be both None")
            return idct2(X)

    def analysis_singular_clean_sensitivity(self, tensor, decline_ratio=None):
        for batch_idx, (x, target, *additional_info) in enumerate(self.test_dataloader_ASR):
            print(target)
            break
        _, base_acc, _ = test_given_model_dataloader(
            self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
        _, base_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        _, base_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)

        original_tensor = copy.deepcopy(tensor)
        acc_list = []
        ca_list = []
        asr_list = []
        U, S, V = torch.svd(tensor)
        original_S = copy.deepcopy(S)
        if S.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            self.logger.info(f"The tensor has {S.shape[-1]} singular elements")
            if decline_ratio is None:
                self.logger.info(f"Each singular value was gradually assigned 0 for analysis")
                for i in range(S.shape[-1]):
                    S.copy_(original_S)
                    S[..., i] = 0
                    with torch.no_grad():
                        temp_tensor = torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)
                        tensor.copy_(temp_tensor)
                    _, temp_acc, _ = test_given_model_dataloader(
                        self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
                    _, temp_ca, _ = test_given_model_dataloader(
                        self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
                    _, temp_asr, _ = test_given_model_dataloader(
                        self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
                    acc_list.append(temp_acc)
                    ca_list.append(temp_ca)
                    asr_list.append(temp_asr)
                    # if i == 10:
                    #     break
                self.logger.info(f"base acc:{base_acc}, acc_list:{acc_list}")
                self.logger.info(f"base ca:{base_ca}, ca_list:{ca_list}")
                self.logger.info(f"base asr:{base_asr}, asr_list:{asr_list}")

            else:
                self.logger.info(f"Every {decline_ratio} of singular values were gradually assigned 0 for analysis")
                step = int(S.shape[-1] * decline_ratio)
                for i in range(int(1 / decline_ratio)):
                    S.copy_(original_S)
                    S[..., i*step:(i+1)*step] = 0
                    with torch.no_grad():
                        temp_tensor = torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)
                        tensor.copy_(temp_tensor)
                    _, temp_acc, _ = test_given_model_dataloader(
                        self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
                    _, temp_ca, _ = test_given_model_dataloader(
                        self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
                    _, temp_asr, _ = test_given_model_dataloader(
                        self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
                    acc_list.append(temp_acc)
                    ca_list.append(temp_ca)
                    asr_list.append(temp_asr)
                self.logger.info(f"base acc:{base_acc}, acc_list:{acc_list}")
                self.logger.info(f"base ca:{base_ca}, ca_list:{ca_list}")
                self.logger.info(f"base asr:{base_asr}, asr_list:{asr_list}")

    def analysis_coefficient_frequency_clean_sensitivity(self, tensor, decline_ratio=0.1):
        for batch_idx, (x, target, *additional_info) in enumerate(self.test_dataloader_ASR):
            print(target)
            break
        _, base_acc, _ = test_given_model_dataloader(
            self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
        _, base_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        _, base_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)

        original_tensor = copy.deepcopy(tensor)
        print(original_tensor)
        acc_list = []
        ca_list = []
        asr_list = []
        X = dct2(tensor)
        original_X = copy.deepcopy(X)
        if X.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            self.logger.info(f"The tensor has {X.shape[-1]} coefficient frequency elements")
            for i in range(int(X.shape[-1])):
                X.copy_(original_X)
                X[i:(i+1)] = 0
                with torch.no_grad():
                    temp_tensor = idct2(X)
                    print(temp_tensor)
                    tensor.copy_(temp_tensor)
                _, temp_acc, _ = test_given_model_dataloader(
                    self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
                _, temp_ca, _ = test_given_model_dataloader(
                    self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
                _, temp_asr, _ = test_given_model_dataloader(
                    self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
                acc_list.append(temp_acc)
                ca_list.append(temp_ca)
                asr_list.append(temp_asr)
            self.logger.info(f"base acc:{base_acc}, acc_list:{acc_list}")
            self.logger.info(f"base ca:{base_ca}, ca_list:{ca_list}")
            self.logger.info(f"base asr:{base_asr}, asr_list:{asr_list}")

    def analysis_singular_clean_sensitivity_four_matrix(self, tensor, decline_ratio=0.1):
        for batch_idx, (x, target, *additional_info) in enumerate(self.test_dataloader_ASR):
            print(target)
            break
        _, base_acc, _ = test_given_model_dataloader(
            self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
        _, base_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        _, base_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)

        original_tensor = copy.deepcopy(tensor)
        acc_list = []
        ca_list = []
        asr_list = []
        tensor_temp, original_shape = reshape_to_closest_2d(tensor)
        print(f"original_shape:{original_shape}")
        U, S, V = torch.svd(tensor_temp)
        original_S = copy.deepcopy(S)
        if S.shape[-1] <= 1:
            # The matrix has rank one and cannot remove the largest singular value component
            return
        else:
            self.logger.info(f"The temp tensor has {S.shape[-1]} singular elements")
            for i in range(S.shape[-1]):
                S.copy_(original_S)
                S[..., i] = 0
                with torch.no_grad():
                    tensor_temp = torch.matmul(torch.matmul(U, torch.diag_embed(S)), V.mT)
                    tensor_temp = restore_from_2d(tensor_temp, original_shape)
                    tensor.copy_(tensor_temp)
                _, temp_acc, _ = test_given_model_dataloader(
                    self.bd_model, self.train_dataloader_subset, self.criterion, self.device)
                _, temp_ca, _ = test_given_model_dataloader(
                    self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
                _, temp_asr, _ = test_given_model_dataloader(
                    self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
                acc_list.append(temp_acc)
                ca_list.append(temp_ca)
                asr_list.append(temp_asr)
            self.logger.info(f"base acc:{base_acc}, acc_list:{acc_list}")
            self.logger.info(f"base ca:{base_ca}, ca_list:{ca_list}")
            self.logger.info(f"base asr:{base_asr}, asr_list:{asr_list}")

    def weight_decompose(self, drop_ratio=None, drop_num=None):
        self.bd_model = get_model(self.args.model, self.args)
        self.bd_model.load_state_dict(torch.load(f"{global_path}/{self.args.save_folder}/parameter.pth"))
        self.bd_model = self.bd_model.to(self.device)
        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"Before weight compose, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

        # with torch.no_grad():
        #     for module in self.bd_model.modules():
        #         if isinstance(module, nn.Conv2d):
        #             if hasattr(module, 'weight'):
        #                 if not random_boolean(0.5):
        #                     continue
        #                 processed_matrix = self.drop_max_singular_conv(module.weight.data, drop_ratio=drop_ratio, drop_num=drop_num)
        #                 if processed_matrix is not None:
        #                     # print(processed_matrix.shape)
        #                     module.weight.data.copy_(processed_matrix)
        #         elif isinstance(module, nn.BatchNorm2d):
        #             if hasattr(module, 'weight'):
        #                 if not random_boolean(0.5):
        #                     continue
        #                 processed_matrix = self.drop_max_dct_coefficient_bn(module.weight.data, drop_ratio=drop_ratio, drop_num=drop_num)
        #                 if processed_matrix is not None:
        #                     module.weight.data.copy_(processed_matrix)
        #         elif isinstance(module, nn.Linear):
        #             if hasattr(module, 'weight'):
        #                 processed_matrix = self.drop_max_singular_linear(module.weight.data, drop_ratio=drop_ratio, drop_num=drop_num)
        #                 if processed_matrix is not None:
        #                     module.weight.data.copy_(processed_matrix)
        #         else:
        #             pass

        module = list(self.bd_model.children())[-1]
        with torch.no_grad():
            if hasattr(module, 'weight'):
                processed_matrix = self.drop_max_singular_linear(module.weight.data, drop_ratio=drop_ratio)
                if processed_matrix is not None:
                    module.weight.data.copy_(processed_matrix)

            # module = self.bd_model.block3.stage_layer[2].conv2
            # if hasattr(module, 'weight'):
            #     processed_matrix = drop_max_singular_view(module.weight.data)
            #     if processed_matrix is not None:
            #         module.weight.data.copy_(processed_matrix)
            # module = self.bd_model.block3.stage_layer[2].conv2
            # if hasattr(module, 'weight'):
            #     processed_matrix = drop_max_singular_view(module.weight.data, 9)
            #     if processed_matrix is not None:
            #         module.weight.data.copy_(processed_matrix)
            # if hasattr(module, 'bias'):
            #     processed_matrix = drop_max_singular(module.bias.data)
            #     if processed_matrix is not None:
            #         module.bias.data.copy_(processed_matrix)

            # module = self.bd_model.bn1
            # if hasattr(module, 'running_mean'):
            #     processed_matrix = drop_max_singular_vector(module.running_mean.data, 100)
            #     if processed_matrix is not None:
            #         module.running_mean.data.copy_(processed_matrix)
            # if hasattr(module, 'running_var'):
            #     print(module.running_var.data)
            #     processed_matrix = drop_max_singular_vector(module.running_var.data)
            #     if processed_matrix is not None:
            #         print(processed_matrix)
            #         module.running_var.data.copy_(processed_matrix)
            # if hasattr(module, 'weight'):
            #     # print(module.weight.data)
            #     processed_matrix = drop_max_singular_vector(module.weight.data, 100)
            #     # print(processed_matrix)
            #     processed_matrix = module.weight.data - processed_matrix
            #     if processed_matrix is not None:
            #         module.weight.data.copy_(processed_matrix)
            # if hasattr(module, 'bias'):
            #     processed_matrix = drop_max_singular_vector(module.bias.data)
            #     if processed_matrix is not None:
            #         module.bias.data.copy_(processed_matrix)

        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"After weight compose, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")
        return clean_ca, bd_asr
        # for batch_idx, (x, target, *additional_info) in enumerate(self.test_dataloader_ASR):
        #     print(target)
        #     break

    def fine_tune(self):
        optimizer = torch.optim.AdamW(self.bd_model.parameters(),
                                      lr=1.e-3,
                                      betas=(0.9, 0.999),
                                      weight_decay=1.e-6)

        for epoch in range(20):
            self.bd_model.train()
            batch_train_loss_list = []
            start_time_ft = time.time()
            for idx, (image, label, *other_info) in enumerate(self.train_dataloader_subset):
                image, label = image.to(self.device), label.to(self.device)
                logits = self.bd_model(image)
                loss = self.criterion(logits, label)
                batch_train_loss_list.append(image.shape[0] * loss.cpu().detach().item())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            end_time_ft = time.time()
            epoch_train_loss_avg = sum(batch_train_loss_list) / len(self.clean_train_dataset_wo_transform)
            self.logger.info(f"epoch:{epoch}, train_loss_avg: {epoch_train_loss_avg}, ----------------"
                             f"time:{end_time_ft - start_time_ft}")

            self.bd_model.eval()
            clean_loss, clean_ca, _ = test_given_model_dataloader(
                self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
            bd_loss, bd_asr, _ = test_given_model_dataloader(
                self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
            self.logger.info(f"Fine-tune epoch:{epoch}, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                             f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

    def set_all_bias_zero(self):
        self.bd_model = get_model(self.args.model, self.args)
        self.bd_model.load_state_dict(torch.load(f"{global_path}/{self.args.save_folder}/parameter.pth"))
        self.bd_model = self.bd_model.to(self.device)
        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"Original, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

        with torch.no_grad():
            for module in self.bd_model.modules():
                if hasattr(module, 'bias'):
                    module.bias.data.copy_(torch.zeros_like(module.bias.data))

        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"After set all bias zero, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

    def set_data_all_zero(self, data):
        # self.bd_model = get_model(self.args.model, self.args)
        # self.bd_model.load_state_dict(torch.load(f"{global_path}/{self.args.save_folder}/parameter.pth"))
        # self.bd_model = self.bd_model.to(self.device)
        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"Original, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

        data.copy_(torch.ones_like(data))

        clean_loss, clean_ca, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_CA, self.criterion, self.device)
        bd_loss, bd_asr, _ = test_given_model_dataloader(
            self.bd_model, self.test_dataloader_ASR, self.criterion, self.device)
        self.logger.info(f"After set all bias zero, test_loss_ca: {clean_loss}, test_acc_ca: {clean_ca}, "
                         f"test_loss_bd: {bd_loss}, test_asr_bd: {bd_asr}")

    def optimize_global_mask(self, alpha=4e-1):
        self.logger.info(f"Start to optimize the global mask")
        self.mask_model = self.mask_model.to(self.device)
        for epoch in range(self.nb_repeat):
            start = time.time()
            lr = self.mask_optimizer.param_groups[0]['lr']
            self.logger.info(f"Mask optimize epoch:{epoch}, lr:{lr}, alpha:{alpha}")
            self.mask_model.eval()
            include_mask(self.mask_model)
            train_loss_predict = 0
            train_loss_mask_l1 = 0
            train_loss_total = 0
            batch_train_acc_list = []
            for batch_idx, (images, labels, *other_info) in enumerate(self.train_dataloader_subset):
                images, labels = images.to(self.device), labels.to(self.device)
                logits = self.mask_model(images)
                pred = logits.argmax(dim=1)
                loss_predict = self.criterion(logits, labels)
                loss_l1 = self.criterion_l1(self.mask_params)
                loss_total = loss_predict + alpha*loss_l1
                self.mask_optimizer.zero_grad()
                loss_total.backward()
                self.mask_optimizer.step()
                clip_mask(self.mask_model)
                # print(f"loss_predict:{loss_predict.cpu().detach().item()}")
                # print(f"loss_l1:{loss_l1.cpu().detach().item()}")
                # print(f"loss_total:{loss_total.cpu().detach().item()}")

                train_loss_predict += loss_predict.cpu().detach().item()
                train_loss_mask_l1 += loss_l1.cpu().detach().item()
                train_loss_total += loss_total.cpu().detach().item()
                batch_train_acc_list.append(pred.eq(labels).sum().item())
                with open(self.save_folder + '/lr_loss_train_step.csv', 'a') as file:
                    writer = csv.writer(file)
                    writer.writerow([loss_predict.cpu().detach().item(),
                                     loss_l1.cpu().detach().item(),
                                     loss_total.cpu().detach().item(),
                                     lr,
                                     alpha])

            self.logger.debug(self.mask_params)
            train_loss_predict_avg = train_loss_predict / self.args.print_every
            train_loss_mask_l1_avg = train_loss_mask_l1 / self.args.print_every
            train_loss_total_avg = train_loss_total / self.args.print_every
            train_acc = sum(batch_train_acc_list) / (self.args.print_every * self.args.batch_size)
            # if train_acc < 0.6:
            #     alpha = alpha * 0.1
            self.mask_lr_scheduler.step()
            time_trained = time.time() - start
            self.logger.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
            self.logger.info(f"Train epoch:{epoch}, train_loss_predict_avg: {train_loss_predict_avg},"
                             f"train_loss_mask_l1_avg: {train_loss_mask_l1_avg},"
                             f"train_loss_total_avg: {train_loss_total_avg}, "
                             f"train_acc: {train_acc} ----------------"
                             f"time:{time_trained}")

            self.mask_model.eval()
            include_mask(self.mask_model)
            test_loss_clean, ca, time_test_clean = test_given_model_dataloader(
                self.mask_model, self.test_dataloader_CA, self.criterion, self.device
            )
            self.logger.info(f"Test clean dataset epoch:{epoch}, test_loss_clean: {test_loss_clean}, "
                             f"test_acc_ca: {ca}, test_time: {time_test_clean}")
            test_loss_backdoor, asr, time_test_backdoor = test_given_model_dataloader(
                self.mask_model, self.test_dataloader_ASR, self.criterion, self.device
            )
            self.logger.info(f"Test backdoor dataset epoch:{epoch}, test_loss_backdoor: {test_loss_backdoor}, "
                             f"test_acc_asr:{asr}, test_time:{time_test_backdoor}")

            self.logger.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")

            with open(self.save_folder + '/lr_loss.csv', 'a') as file:
                writer = csv.writer(file)
                writer.writerow([epoch, lr, train_loss_predict_avg, train_loss_mask_l1_avg, train_loss_total_avg,
                                 test_loss_clean, ca, test_loss_backdoor, asr])

        # plot_loss_step(self.save_folder + '/lr_loss_train_step.csv', f"{self.save_folder}/lr_loss_train_step.png")
        mask_dict = {"mask_params": self.mask_params}
        torch.save(mask_dict, self.save_folder + '/mask_dict.dict')

    def prune_by_threshold(self, threshold=0.2):
        self.logger.info("---------------  Begin Pruning ---------------")
        with torch.no_grad():
            for i in range(len(self.mask_params)):
                self.logger.info(f"mask_params: {self.mask_params[i]}")
                temp_position_prune = self.mask_params[i] < threshold
                self.mask_params[i][temp_position_prune] = 0.0
                temp_position_reserve = self.mask_params[i] >= threshold
                self.mask_params[i][temp_position_reserve] = 1.0

        self.logger.debug(self.mask_params)
        test_loss_clean, ca, time_test_clean = test_given_model_dataloader(
            self.mask_model, self.test_dataloader_CA, self.criterion, self.device
        )
        self.logger.info(f"After SVD Pruning, test_loss_clean: {test_loss_clean}, "
                         f"test_acc_ca: {ca}, test_time: {time_test_clean}")
        test_loss_backdoor, asr, time_test_backdoor = test_given_model_dataloader(
            self.mask_model, self.test_dataloader_ASR, self.criterion, self.device
        )
        self.logger.info(f"After SVD Pruning, test_loss_backdoor: {test_loss_backdoor}, "
                         f"test_acc_asr:{asr}, test_time:{time_test_backdoor}")

    def __del__(self):
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()
        # print("Logger resources released.")

if __name__ == '__main__':

    start_time = time.time()
    a = WD(attack_yaml_path="",
           defense_yaml_path="",
           save_folder_path="")
    a.weight_decompose(drop_ratio=0.2)
    # a.fine_tune()
    # a.analysis_singular_clean_sensitivity(a.bd_model.conv_unit[1].weight.data)
    # a.analysis_singular_clean_sensitivity_four_matrix(a.bd_model.conv_unit[4].weight.data)
    # a.analysis_coefficient_frequency_clean_sensitivity(a.bd_model.conv_unit[5].weight.data)
    # a.set_all_bias_zero()
    # a.set_data_all_zero(a.bd_model.bn1.weight.data)
    # a.optimize_global_mask()
    # a.prune_by_threshold()

    time_used = time.time() - start_time
    max_allocated = torch.cuda.max_memory_allocated(a.device)
    gpu_memory = max_allocated / 1024 ** 2
    a.logger.info(f"time: {time_used:.2f}s, GPU memory: {max_allocated / 1024 ** 2} MB")

    # ca_list = []
    # asr_list = []
    # k_list = [i * 0.1 for i in range(11)]
    # for i in k_list:
    #     a = WD(attack_yaml_path="config/attack/badnet/bd_cifar10_WRN28.yaml",
    #            defense_yaml_path="config/defense/wd/cifar10.yaml",
    #            save_folder_path="record/defense/WD/badnet_cifar10_WRN28")
    #     ca, asr = a.weight_decompose(drop_ratio=i)
    #     ca_list.append(ca)
    #     asr_list.append(asr)
    #     del a
    # print(ca_list)
    # print(asr_list)


