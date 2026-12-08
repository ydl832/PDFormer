# sys
import os
import sys
import numpy as np
import random
import pickle

# torch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision import datasets, transforms
from .ntu_read_skeleton import read_xyz
# visualization
import time
from scipy.signal import stft

# operation
from . import tools

small = False

class Feeder_PD(torch.utils.data.Dataset):
    """ Feeder for skeleton-based action recognition
    Arguments:
        data_path: the path to '.npy' data, the shape of data should be (N, C, T, V, M)
        label_path: the path to label
        random_choose: If true, randomly choose a portion of the input sequence
        random_shift: If true, randomly pad zeros at the begining or end of sequence
        window_size: The length of the output sequence
        normalization: If true, normalize input sequence
        debug: If true, only use the first 100 samples
    """

    def __init__(self,
                 data_path,
                 dino_path,
                 label_path,
                 random_shift=False,
                 p_interval=1,
                 mirroring=False,
                 mmap=False,
                 vel = True,
                 random_translation = False,
                 normalization = False):
                 
        self.data_path = data_path
        self.dino_path = dino_path
        self.label_path = label_path
        
        self.random_shift = random_shift
        self.load_data(mmap)
        self.vel = vel
        self.p_interval = p_interval
        if normalization:
            self.get_mean_map()
        self.mirroring = mirroring
        self.translation = random_translation
        self.normalization = normalization

    def load_data(self, mmap):
        # data: N C V T M  (100,3,125,21,1)
        
        # load label
        data = np.loadtxt(self.label_path, dtype=str)
        self.sample_name = data[:, 0]  
        self.label = data[:, 1].astype(int) 

        # load data
        if mmap:
            self.data = np.load(self.data_path, mmap_mode='r+')
            self.dino = np.load(self.dino_path, mmap_mode='r+')
        else:
            self.data = np.load(self.data_path)
            self.dino = np.load(self.dino_path)

        self.N, self.C, self.T, self.V, self.M = self.data.shape
        
        self.N2, self.T2, self.C2 = self.dino.shape
        #print(self.dino.shape)
        #print(self.data.shape)
    def get_mean_map(self):
        data = self.data
        N, C, T, V, M = data.shape
        self.mean_map = data.mean(
            axis=2, keepdims=True).mean(
            axis=4, keepdims=True).mean(axis=0)
        self.std_map = data.transpose((0, 2, 4, 1, 3)).reshape(
            (N * T * M, C * V)).std(axis=0).reshape((C, 1, V, 1))

    def random_translation(self, ske_data):
        translate = np.eye(3)  
        random.random()
        t_x = random.uniform(-0.03, 0.03)  
        t_y = random.uniform(-0.03, 0.03)
        t_z = random.uniform(-0.03, 0.03)

        translate[0, 0] = translate[0, 0] + t_x
        translate[1, 1] = translate[1, 1] + t_y
        translate[2, 2] = translate[2, 2] + t_z

        data = np.dot(ske_data, translate)
        return data


    def __len__(self):
        return len(self.label)

    def __iter__(self):
        return self

    def __getitem__(self, index):
        # get data
        index = index % len(self.data)
        
        data_numpy = np.array(self.data[index])
        dino_numpy = np.array(self.dino[index])
        label = self.label[index]
        sample=self.sample_name[index]
        
        C, T, V, M = data_numpy.shape
        
        # normalization
        if self.normalization:
            data_numpy = (data_numpy - self.mean_map) / self.std_map


        # Using the trajectory of joint 0
        trajectory = data_numpy[:, :, 0]
        data_numpy = data_numpy - data_numpy[:, :, 0:1]
        # Restoring the original trajectory of joint 0
        data_numpy[:, :, 0] = trajectory

        if self.translation:
            data_numpy = np.transpose(data_numpy, (3, 1, 2, 0))
            data_numpy = self.random_translation(data_numpy)
            data_numpy = np.transpose(data_numpy, (3, 1, 2, 0))
            
        if self.vel:
            data_numpy[:, :-1] = data_numpy[:, 1:] - data_numpy[:, :-1]
            #data_numpy[:, -1] = 0
            data_numpy = data_numpy[:, :-1]
        else:
            velocity = data_numpy[:, 1:] - data_numpy[:, :-1]
            acceleration = velocity[:, 1:] - velocity[:, :-1]
            data_numpy[:, :-2] = acceleration
            data_numpy[:, -2:] = np.zeros_like(data_numpy[:, -2:])
            
        if self.random_shift:
            data_numpy = tools.random_shift(data_numpy)

        if self.mirroring and bool(torch.bernoulli((0.5) * torch.ones(1))):
            data_numpy = tools.mirroring_v1(data_numpy)

        return data_numpy, dino_numpy, label, sample



