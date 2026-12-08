#!/usr/bin/env python
import torch.optim as optim
import torch
import functools
import sys
import json
# import adamod
import inspect
import torch.nn as nn
from torch.utils.data import DataLoader
from sacred.utils import apply_backspaces_and_linefeeds
from sacred.observers import MongoObserver
import configargparse as argparse
from sklearn.metrics import confusion_matrix
from arg_types import arg_boolean, arg_dict
import argparse
import os
import time
import adamod
import numpy as np
import yaml
import pickle
import networkx as nx
from tensorboardX import SummaryWriter
from collections import OrderedDict
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
# torch
from torch.autograd import Variable
# mongodb
import os
import random
import pandas as pd
from collections import defaultdict
#from OLoss import CrossEntropyLoss, ordinal
from decision_making_finger import Loss_calculate
import torch.nn.functional as F

incidence = np.array([])

name_exp = 'prova20'
writer = SummaryWriter('./' + name_exp)
use_gpu = True
torch.cuda.set_device('cuda:0')

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# parameter priority: command line > config > default
def get_parser():
    parser = argparse.ArgumentParser(
        description='Spatial Temporal Graph Convolution Network')
    parser.add_argument('--val_split', type=int, default=0.2)
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--log_dir', type=str,
                        default="./checkpoints/" + name_exp)
    parser.add_argument('--exp_name', type=str, default=name_exp)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--clip_grad_norm', type=float, default=0.5)
    parser.add_argument('--writer_enabled', type=arg_boolean, default=True)
    parser.add_argument('--gcn0_flag', type=arg_boolean, default=False)
    parser.add_argument('--scheduling_lr', type=arg_boolean, default=True)
    parser.add_argument('--complete', type=arg_boolean, default=True)
    parser.add_argument('--bn_flag', type=arg_boolean, default=True)
    parser.add_argument('--accumulating_gradients', type=arg_boolean, default=False)
    parser.add_argument('--optimize_every', type=int, default=2)
    parser.add_argument('--clip', type=arg_boolean, default=False)
    parser.add_argument('--validation_split', type=arg_boolean, default=False)
    parser.add_argument('--data_mirroring', type=arg_boolean, default=False)
    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument(
        '--work-dir',
        default='./' + name_exp,
        help='the work folder for storing results')
    parser.add_argument(
        '--config',
        default='./train_finger.yaml',
        help='path to the configuration file')

    # processor
    parser.add_argument(
        '--phase', default='train', help='must be train or test')
    parser.add_argument(
        '--save_score',
        type=str2bool,
        default=True,
        help='if ture, the classification score will be stored')

    # visulize and debug
    parser.add_argument(
        '--seed', type=int, default=13696642, help='random seed for pytorch')
    parser.add_argument(
        '--training', type=str2bool, default=True, help='training or testing mode')

    parser.add_argument(
        '--log-interval',
        type=int,
        default=50,
        help='the interval for printing messages (#iteration)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=10,
        help='the interval for storing models (#iteration)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=1,
        help='the interval for evaluating models (#iteration)')
    parser.add_argument(
        '--print-log',
        type=str2bool,
        default=True,
        help='print logging or not')
    parser.add_argument(
        '--show-topk',
        type=int,
        default=[1, 2],
        nargs='+',
        help='which Top K accuracy will be shown')

    # feeder
    parser.add_argument(
        '--feeder', default='feeder.Feeder', help='data loader will be used')
    parser.add_argument(
        '--feeder_augmented', default='feeder.feeder_augmented', help='data loader will be used')

    parser.add_argument(
        '--num-worker',
        type=int,
        default=10,
        help='the number of worker for data loader')
    parser.add_argument(
        '--train-feeder-args',
        default=dict(),
        help='the arguments of data loader for training')
#    parser.add_argument(
#        '--compare-feeder-args',
#        default=dict(),
#        help='the arguments of data loader for compare')        
    parser.add_argument(
        '--test-feeder-args',
        default=dict(),
        help='the arguments of data loader for test')

#    parser.add_argument(
#        '--train_feeder_args_new',
#        default=dict(),
#        help='the arguments of data loader for training')
#    parser.add_argument(
#        '--test_feeder_args_new',
#        default=dict(),
#        help='the arguments of data loader for test')
    # model
    
    parser.add_argument('--model', default=None, help='the model will be used')
    parser.add_argument(
        '--model-args',
        type=dict,
        default=dict(),
        help='the arguments of model')
    parser.add_argument(
        '--weights',
        default=None,
        help='the weights for network initialization')
    parser.add_argument(
        '--ignore-weights',
        type=str,
        default=[],
        nargs='+',
        help='the name of weights which will be ignored in the initialization')

    # optim
    parser.add_argument(
        '--scheduler', type=float, default=0, help='initial learning rate')
    parser.add_argument(
        '--base-lr', type=float, default=0.1, help='initial learning rate')
    parser.add_argument(
        '--step',
        type=int,
        default=[20, 40, 60],
        nargs='+',
        help='the epoch where optimizer reduce the learning rate')
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        nargs='+',
        help='the indexes of GPUs for training or testing')
    parser.add_argument('--optimizer', default='SGD', help='type of optimizer')
    parser.add_argument(
        '--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument(
        '--batch-size', type=int, default=256, help='training batch size')
    parser.add_argument(
        '--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument(
        '--start-epoch',
        type=int,
        default=0
        ,
        help='start training from which epoch')
    parser.add_argument(
        '--num_epoch',
        type=int,
        default=120,
        help='stop training in which epoch')
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--display_by_category',
        type=str2bool,
        default=False,
        help='if ture, the top k accuracy by category  will be displayed')
    parser.add_argument(
        '--display_recall_precision',
        type=str2bool,
        default=False,
        help='if ture, recall and precision by category  will be displayed')

    return parser


class Processor():
    """ 
        Processor for Skeleton-based Action Recgnition
    """

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        #self.load_data()
        #self.load_model()
        #self.load_optimizer()
        self.seen = 0
        #self.best_accuracy = 0
        self.params = arg
        self.graph = nx.Graph()
        self.num_joints = 21
        #self.best_epoch = 0

    def save_checkpoint(self, path, filename, epoch):
        os.makedirs(path, exist_ok=True)

        try:
            torch.save({'epoch': epoch,
                        'best_epoch': self.best_epoch,
                        'best_epoch_score': self.best_accuracy,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict()
                        }, os.path.join(path, filename))

        except Exception as e:
            print("An error occurred while saving the checkpoint:")
            print(e)

    def load_checkpoint(self, path, filename):
        ckpt_path = os.path.join(path, filename)

        checkpoint = torch.load(ckpt_path)
        self.epoch = checkpoint['epoch']
        self.best_epoch = checkpoint['best_epoch']
        self.best_epoch_score = checkpoint['best_epoch_score']
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    def json_params(self, savedir):
        try:
            dict_params = vars(self.params)
            json_path = os.path.join(savedir, "params.json")

            with open(json_path, 'w') as fp:
                json.dump(dict_params, fp)
        except Exception as e:
            print("An error occurred while saving parameters into JSON:")
            print(e)

    def load_data(self, fold):
        #Feeder = import_class(self.arg.feeder)

        base_path = "/data/yande/PDformer/data/owndataset/"
        skeleton_path = os.path.join(base_path, f"finger_tapping_skeleton.npy")
        dino_path = os.path.join(base_path, "finger_tapping_dinov2_motion.npy")
        label_path = "/data/yande/PDformer/data/owndataset/Processed(2nd)/finger_tapping_combined.txt"

        skeleton_data = np.load(skeleton_path)
        dino_data = np.load(dino_path)
        label_df = pd.read_csv(label_path, sep=None, engine='python', skiprows='1')
    
        assert len(skeleton_data) == len(dino_data) == len(label_df), "inconsist data length"
        
        labels = label_df.values
        identities = label_df.iloc[:, -1].values
        
        identity_to_indices = defaultdict(list)
        for i, name in enumerate(identities):
            identity_to_indices[name].append(i)
        unique_ids = list(identity_to_indices.keys())
        
        folds = [unique_ids[i::10] for i in range(10)]
        val_ids = folds[fold]

        
        train_ids = [id_ for id_ in unique_ids if id_ not in val_ids]
        
        train_indices = [i for id_ in train_ids for i in identity_to_indices[id_]]
        val_indices = [i for id_ in val_ids for i in identity_to_indices[id_]]
        
        print(val_ids)
        print("the number of id: ", len(folds))
        print(labels[val_indices])

        train_data = {
            'skeleton': skeleton_data[train_indices],
            'dino': dino_data[train_indices],
            'label': labels[train_indices]
        }

        val_data = {
            'skeleton': skeleton_data[val_indices],
            'dino': dino_data[val_indices],
            'label': labels[val_indices]
        }
    
        train_feeder_args = {
              'skeleton': train_data['skeleton'],
              'dino': train_data['dino'],
              'label': train_data['label'],
              'random_shift': False,
              'normalization': True,
              'random_translation': True,
              'mirroring': True,
              'vel': True
             }
        test_feeder_args = {
            'skeleton': val_data['skeleton'],
            'dino': val_data['dino'],
            'label': val_data['label'],
            'vel': True,
            'normalization': True
        }

        Feeder = import_class(self.arg.feeder)

        self.data_loader = dict()

        self.trainLoader = Feeder(**train_feeder_args)
        self.testLoader = Feeder(**test_feeder_args)

        print('trainLoader=testLoader:',self.trainLoader == self.testLoader)

        print("Train size: ", len(self.trainLoader))
        print("Test size: ", len(self.testLoader))

        # FIX ME SHUFFLE
        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=self.trainLoader,
                batch_size=self.arg.batch_size,
                #shuffle=True,
                num_workers=self.arg.num_worker)#, sampler=sampler)
                
        self.data_loader['val'] = torch.utils.data.DataLoader(
            dataset=self.testLoader,
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker)

        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=self.testLoader,
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker)

        
    def load_model(self):
        output_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_device = output_device
        Model = import_class(self.arg.model)
        
        self.model = Model(**self.arg.model_args).cuda(output_device)
        self.loss_ce = nn.CrossEntropyLoss().to(output_device)
        self.loss = Loss_calculate().to(output_device)
        #self.loss_sm = CrossEntropyLoss().to(output_device)
        #self.text_encoder = TextEncoder().to(output_device)
        #self.text_feature = torch.load('/home/yande/ST-TR/code/checkpoints/text_feature.pt').cuda(output_device)

        if self.arg.weights:
            self.print_log('Load weights from {}.'.format(self.arg.weights))
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'r') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights)


            weights = OrderedDict(
                [[k.split('module.')[-1],
                  v.cuda(output_device)] for k, v in weights.items()])

            for w in self.arg.ignore_weights:
                if weights.pop(w, None) is not None:
                    self.print_log('Sucessfully Remove Weights: {}.'.format(w))
                else:
                    self.print_log('Can Not Remove Weights: {}.'.format(w))

            try:
                self.model.load_state_dict(weights)
#                self.model.fcn = nn.Conv1d(256, 4, kernel_size=1).cuda(output_device)
            except:
                state = self.model.state_dict()
                diff = list(set(state.keys()).difference(set(weights.keys())))
                print('Can not find these weights:')
                for d in diff:
                    print('  ' + d)
                state.update(weights)
                self.model.load_state_dict(state)
                
        
    def load_optimizer(self):
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)

            optimor = optim.SGD
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adamod':
            self.optimizer = adamod.AdaMod(self.model.parameters(), lr=self.arg.base_lr, beta3=0.999)
            print("I am using Adamod")

        else:
            raise ValueError()

    def save_arg(self):
        # save arg
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open('{}/config.yaml'.format(self.arg.work_dir), 'w') as f:
            yaml.dump(arg_dict, f)

    def adjust_learning_rate(self, epoch):
        if self.arg.optimizer == 'SGD' or self.arg.optimizer == 'Adam' or self.arg.optimizer == 'Adamod':
            lr = self.arg.base_lr

            step = self.arg.step
            
            lr = self.arg.base_lr * (
                        0.1 ** np.sum(epoch >= np.array(step)))

            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        else:
            raise ValueError()

    def print_time(self):
        localtime = time.asctime(time.localtime(time.time()))
        self.print_log("Local current time :  " + localtime)

    def print_log(self, str, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            str = "[ " + localtime + ' ] ' + str
        print(str)
        if self.arg.print_log:
            with open('{}/log.txt'.format(self.arg.work_dir), 'a') as f:
                print(str, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time
    
    def calculate_accuracy(self, outputs, targets):
        probs = torch.sigmoid(outputs)
        preds = torch.sum(probs > 0.5, dim=1)
        accuracy = (preds == targets).float().mean()
        return accuracy.item()

    def train(self, epoch, save_model=True):
        self.model.train()
        #self.print_log('Training epoch: {}'.format(epoch + 1))
        loader = self.data_loader['train']
        #loader_c = self.data_loader['comp']
        lr = self.arg.base_lr
        lr = self.adjust_learning_rate(epoch)
        loss_value = []
        conf_matrix_train = 0
        train_total = 0
        train_correct = 0
        train_correct_1 = 0
        self.record_time()
        #class_total = list(0. for i in range(0, self.arg.model_args['num_class']+1))
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)
        
        for batch_idx, (data, dino, soft_label, hard_label, name) in enumerate(loader):
            
            #print(data.shape, dino.shape)
            data = Variable(
                data.float().cuda(self.output_device), requires_grad=False)
            dino = Variable(
                dino.float().cuda(self.output_device), requires_grad=False)
            soft_label = Variable(soft_label.long().cuda(self.output_device), requires_grad=False)
            label = Variable(hard_label.long().cuda(self.output_device), requires_grad=False)

            timer['dataloader'] = timer['dataloader'] +self.split_time()
            
            token_s, token_d, feature_s = self.model(data, dino)

            output_s, output_d, preds_ts, loss = self.loss(token_s, token_d, feature_s, soft_label, label)
            preds_s = output_s
            preds_d = output_d

            # backward
            self.optimizer.zero_grad()
            torch.autograd.set_detect_anomaly(True)
            loss.backward()
            self.optimizer.step()
            loss_value.append(loss.data.item())
            
            train_total = train_total + label.size(0)
            train_correct = train_correct + (preds_s == label).sum().item()
            train_correct_1 = train_correct_1 + (preds_d == label).sum().item()
            acc = (train_correct / train_total) * 100
            timer['model'] = timer['model'] + self.split_time()

            info = {
                'loss-Train': loss,
                'accuracy-Train': acc,
            }

            # Print statistics every 20 batches
            if (batch_idx + 1) % 10 == 0:

                # Get training statistics.
                stats_train = 'Training: Epoch [{}/{}], Loss: {}, Training Accuracy: {}, lr:{:.6f} '.format(epoch,
                                                                                                           self.arg.num_epoch,
                                                                                                           loss.item(),
                                                                                                           acc, lr)
                print(stats_train)

                step = epoch * len(loader) + batch_idx

                # Print tensorboard info
                for tag, value in info.items():
                    writer.add_scalar(tag, value, step)

                for name, param in self.model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        writer.add_scalar("gradients/" + name, param.grad.norm(2).item(), step)

            timer['statistics'] = timer['statistics']+ self.split_time()

        # statistics of time consumption and loss
        proportion = {
            k: '{:02d}%'.format(int(round(v * 100 / sum(timer.values()))))
            for k, v in timer.items()
        }


        if True:
            #print("saving!")
            model_path = '{}/epoch{}_model.pt'.format(self.arg.work_dir,
                                                      epoch + 1)
            state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1],
                                    v.cpu()] for k, v in state_dict.items()])
            torch.save(weights, model_path)
            
        total_acc = ((train_correct + train_correct_1)/(train_total*2)) * 100
        return round(total_acc,3)


    def val(self, epoch, save_score=False, loader_name=['val']):
        self.model.eval()
        #self.print_log('Eval epoch: {}'.format(epoch + 1))
        val_correct = 0
        conf_matrix_val = 0
        val_total = 0
        val_correct_1 = 0
        val_total_1 = 0
        val_correct_2 = 0
        val_correct_3 = 0
        
        for ln in loader_name:
            loss_value = []
            score_frag = []
            labels_list = []
            preds_s_list = []
            preds_d_list = []
            for batch_idx, (data, dino, soft_label, hard_label, name) in enumerate(self.data_loader[ln]):
                data = Variable(data.float().cuda(self.output_device), requires_grad=False)
                dino = Variable(dino.float().cuda(self.output_device), requires_grad=False)
                soft_label = Variable(soft_label.long().cuda(self.output_device), requires_grad=False)
                label = Variable(hard_label.long().cuda(self.output_device), requires_grad=False)
                
                with torch.no_grad():
                    token_s, token_d, feature_s = self.model(data, dino)
                    
                    output_s, output_d, preds_t, loss = self.loss(token_s, token_d, feature_s, soft_label, label)
                    probs_s = F.softmax(token_s, dim=1)
                    probs_d = F.softmax(token_d, dim=1)
                    _, preds = torch.max(probs_s*0.5 + probs_d*0.5, 1)
                    preds_s = preds
                    preds_d = preds
                    preds_t = preds

                score_frag.append(output_s.data.cpu().numpy())
                loss_value.append(loss.data.item())

                labels_list.append(label)
                labels = torch.cat(labels_list, dim=0)
                preds_s_list.append(preds_s)
                preds_s_all = torch.cat(preds_s_list, dim=0)
                preds_d_list.append(preds_d)
                preds_d_all = torch.cat(preds_d_list, dim=0)
                
                # accuracy calculation
                val_total = val_total+label.size(0)
                val_correct = val_correct+(preds_s == label).double().sum().item()
                val_accuracy = (val_correct / val_total) * 100
                                
                #val_total_1 = val_total_1+label.size(0)
                val_correct_1 = val_correct_1+(preds_d == label).double().sum().item()
                val_accuracy_1 = (val_correct_1 / val_total) * 100
                
#                val_correct_2 = val_correct_2+(preds_t == label).double().sum().item()
#                val_accuracy_2 = (val_correct_2 / val_total) * 100
                
                #c = (label == preds_s.squeeze()).float()
                
                    
                info = {
                    'loss-Val': loss,
                    'accuracy-val': val_accuracy
                }

            score = np.concatenate(score_frag)

            stats_val = 'Validation: Epoch [{}/{}], Samples [{}/{}], VAL pose: {}, VAL dino: {}'.format(
                epoch,
                self.arg.num_epoch,
                val_correct,
                val_total,
                val_accuracy,
                val_accuracy_1)

            print(stats_val)

            #
            step = (epoch + 1) * (len(self.data_loader['train']) / (self.arg.optimize_every))
        
        return val_accuracy, val_accuracy_1, labels, preds_s_all, preds_d_all



    def start(self, fold):

        patience = 30
        patient_counter = 0
        for fold in range(fold, fold+1): 
            self.load_model()
            self.load_optimizer()
            self.best_accuracy = 0
            self.best_accuracy_pose = 0
            self.best_accuracy_dono = 0
            self.test_accuracy = 0
            self.best_epoch = 0
            self.pred_label1_best = None
            self.pred_label2_best = None
            self.pred_label_best = None
            self.pred_pose_at_best = None
            self.pred_dino_at_best = None
            best_confusion_matrix_vq = None
            best_confusion_matrix_sm = None
            print(f'Current fold is: {fold}')  
            
            self.load_data(fold)

            if self.arg.phase == 'train':
                self.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))
                for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
    
                    save_model = ((epoch + 1) % self.arg.save_interval == 0) or (
                            epoch + 1 == self.arg.num_epoch)
                    eval_model = ((epoch + 1) % self.arg.eval_interval == 0) or (
                            epoch + 1 == self.arg.num_epoch)
    
                    train_acc = self.train(epoch, save_model=save_model)
                    if eval_model:
                        accuracy_pose, accuracy_dino, labels, pred_label_pose, pred_label_dino = self.val(
                            epoch,
                            save_score=self.arg.save_score,
                            loader_name=['val'])
                        accuracy = max(accuracy_pose, accuracy_dino)
                        if (accuracy <= self.best_accuracy):
                            patient_counter += 1
                        else:
                            self.best_epoch = epoch
                            self.best_accuracy = accuracy
                            patient_counter = 0
                            self.pred_pose_at_best = pred_label_pose
                            self.pred_dino_at_best = pred_label_dino
                            if accuracy == accuracy_pose:
                                self.pred_label1_best = pred_label_pose
                                self.pred_label_best = pred_label_pose
                            elif accuracy == accuracy_dino:
                                self.pred_label2_best = pred_label_dino
                                self.pred_label_best = pred_label_dino
#                            elif accuracy == accuracy_text:
#                                # text?????????dino???????
#                                self.pred_label2_best = pred_label_dino
#                                self.pred_label_best = pred_label_dino

                        if patient_counter == patience:
                            print("Early stopped!")
                            break
                    else:
                        pass
                    
                    print('best_acc:',self.best_accuracy, 'best_epoch:', self.best_epoch+1, '\n')
                print('best_acc:',self.best_accuracy, 'best_epoch:', self.best_epoch+1)
                
                file = open('/data/yande/PDformer/best_acc.txt', 'a')
                file.write(str(self.best_accuracy) + ' ' + str(self.best_epoch+1) + '   fold: ' + str(fold))
                file.write('\n')
                file.close()
                 
        return (
            labels,
            self.pred_label_best,
            self.pred_pose_at_best,
            self.pred_dino_at_best,
        )

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


if __name__ == '__main__':

    all_labels = []
    all_preds_best = []
    fold_acc_best = []
    fold_acc_pose = []
    fold_acc_dino = []
    fold_precision_best = []
    fold_recall_best = []
    fold_f1_best = []

    for fold in range(10):

        parser = get_parser()
        p = parser.parse_args()
        if p.config is not None:
            with open(p.config, 'r') as f:
                default_arg = yaml.safe_load(f)
            key = vars(p).keys()
            for k in default_arg.keys():
                if k not in key:
                    print('WRONG ARG: {}'.format(k))
                    assert (k in key)
            parser.set_defaults(**default_arg)

        set_seed(1)
        arg = parser.parse_args()
        processor = Processor(arg)
        true_labels, pred_label_best, pred_pose_at_best, pred_dino_at_best = processor.start(
            fold)

        all_labels.append(true_labels)
        all_preds_best.append(pred_label_best)

        n = true_labels.size(0)
        fold_acc_best.append(
            (pred_label_best == true_labels).double().sum().item() / n)
        fold_acc_pose.append(
            (pred_pose_at_best == true_labels).double().sum().item() / n)
        fold_acc_dino.append(
            (pred_dino_at_best == true_labels).double().sum().item() / n)

        yt = true_labels.cpu().numpy().reshape(-1)
        ypb = pred_label_best.cpu().numpy().reshape(-1)
        fold_precision_best.append(
            precision_score(yt, ypb, average='weighted', zero_division=0))
        fold_recall_best.append(
            recall_score(yt, ypb, average='weighted', zero_division=0))
        fold_f1_best.append(
            f1_score(yt, ypb, average='weighted', zero_division=0))

    all_true_labels = torch.cat(all_labels, dim=0)
    all_best_labels = torch.cat(all_preds_best, dim=0)

    acc = ((all_best_labels == all_true_labels).double().sum().item()) / len(
        all_true_labels)
    y_true = all_true_labels.cpu().numpy()
    y_pred = all_best_labels.cpu().numpy()

    precision = precision_score(
        y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    acc_best_arr = np.asarray(fold_acc_best, dtype=np.float64)
    acc_pose_arr = np.asarray(fold_acc_pose, dtype=np.float64)
    acc_dino_arr = np.asarray(fold_acc_dino, dtype=np.float64)
    std_best = acc_best_arr.std(ddof=1) if len(acc_best_arr) > 1 else 0.0
    std_pose = acc_pose_arr.std(ddof=1) if len(acc_pose_arr) > 1 else 0.0
    std_dino = acc_dino_arr.std(ddof=1) if len(acc_dino_arr) > 1 else 0.0

    prec_best_arr = np.asarray(fold_precision_best, dtype=np.float64)
    rec_best_arr = np.asarray(fold_recall_best, dtype=np.float64)
    f1_best_arr = np.asarray(fold_f1_best, dtype=np.float64)
    std_prec = prec_best_arr.std(ddof=1) if len(prec_best_arr) > 1 else 0.0
    std_rec = rec_best_arr.std(ddof=1) if len(rec_best_arr) > 1 else 0.0
    std_f1 = f1_best_arr.std(ddof=1) if len(f1_best_arr) > 1 else 0.0

    print('Total best accuracy across all folds: ', acc)
    print('Total best precision (weighted): ', precision)
    print('Total best recall (weighted):    ', recall)
    print('Total best F1 score (weighted):  ', f1)
    print('Per-fold acc (best branch): ', acc_best_arr)
    print('Per-fold acc (pose):        ', acc_pose_arr)
    print('Per-fold acc (dino):        ', acc_dino_arr)
    print('Mean +/- std across folds (best):  {:.4f} +/- {:.4f}'.format(
        acc_best_arr.mean(), std_best))
    print('Mean +/- std across folds (pose): {:.4f} +/- {:.4f}'.format(
        acc_pose_arr.mean(), std_pose))
    print('Mean +/- std across folds (dino): {:.4f} +/- {:.4f}'.format(
        acc_dino_arr.mean(), std_dino))
    print('Per-fold precision weighted (best): ', prec_best_arr)
    print('Per-fold recall weighted (best):    ', rec_best_arr)
    print('Per-fold F1 weighted (best):        ', f1_best_arr)
    print('Mean +/- std across folds precision (best, weighted): {:.4f} +/- {:.4f}'.format(
        prec_best_arr.mean(), std_prec))
    print('Mean +/- std across folds recall (best, weighted):    {:.4f} +/- {:.4f}'.format(
        rec_best_arr.mean(), std_rec))
    print('Mean +/- std across folds F1 (best, weighted):        {:.4f} +/- {:.4f}'.format(
        f1_best_arr.mean(), std_f1))

    os.makedirs('./checkpoints', exist_ok=True)
    np.save('./checkpoints/y_true_finger_3.npy', all_true_labels.cpu())
    np.save('./checkpoints/y_best_finger_3.npy', all_best_labels.cpu())
    np.savez(
        './checkpoints/finger_fold_metrics_3.npz',
        acc_best=acc_best_arr,
        acc_pose=acc_pose_arr,
        acc_dino=acc_dino_arr,
        precision_best=prec_best_arr,
        recall_best=rec_best_arr,
        f1_best=f1_best_arr,
        fold_ids=np.arange(len(acc_best_arr), dtype=np.int32),
    )













