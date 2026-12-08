import torch
import clip
import torch.nn as nn
import os
import torch.nn.functional as F


def feature_clip():
    model, preprocess = clip.load("ViT-B/32", device="cuda" if torch.cuda.is_available() else "cpu")
    text_encoder = model.encode_text
    text_token = clip.tokenize
    return text_encoder, text_token

class TextEncoder(nn.Module):
    def __init__(self):
        super(TextEncoder, self).__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.text_encoder, self.text_token = feature_clip()
        self.fc = nn.Linear(512,192)
        self.bn = nn.BatchNorm1d(192)
        self.relu = nn.ReLU()

    def forward(self):
        template = "A video with {} symptoms of Parkinson's disease."
#        "A video with {} symptoms of Parkinson's disease.",  95.59, 16
#                     "The person shows {} signs of Parkinson's disease.",
                     #This is a case of {} severity in Parkinson's disease.
        #text_features = []
        texts = []
        labels=["normal", "slight", "mild", "moderate or severe"]
        for label in labels:
            text = template.format(label)
            texts.append(text)        
        token_text = self.text_token(labels).to(self.device)
        
       # with torch.no_grad():
        text_embed = self.text_encoder(token_text).type(torch.FloatTensor).cuda()
        text_feature = self.relu(self.bn(self.fc(text_embed)))
        
        return text_feature


class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()

    def forward(self, preds, targets):
        
        log_probs = F.log_softmax(preds, dim=1)
        
        #target_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        loss = -torch.sum(targets * log_probs,dim=1)
        loss = torch.mean(loss)
        
        return loss

class CrossEntropyLoss_sm(nn.Module):
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()

    def forward(self, preds, targets):
        
        log_probs = F.log_softmax(preds, dim=1)
        
        target_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        loss = -torch.sum(targets * log_probs,dim=1)
        loss = torch.mean(loss)
        
        return loss

class Loss_calculate(nn.Module):

    def __init__(self):
        super(Loss_calculate, self).__init__()
        self.text_encoder = TextEncoder().to("cuda")
        self.loss_s = nn.CrossEntropyLoss().to("cuda")
        self.loss_d = nn.CrossEntropyLoss().to("cuda")
        self.loss_sm = CrossEntropyLoss().to("cuda")
        #self.loss_sm_d = CrossEntropyLoss().to("cuda")
        #self.fc1 = nn.Linear(256, 4)

    def forward(self, token_s, token_d, feature_s, soft_label, hard_label):
        
        _, preds_s = torch.max(token_s,1)
        _, preds_d = torch.max(token_d,1)   
        #_, preds_t = torch.max(simi_s,1) 

        loss_s = self.loss_s(token_s, hard_label)
        loss_d = self.loss_d(token_d, hard_label)

        #loss = loss_s
        loss = loss_s + loss_d
        
        return preds_s, preds_d, preds_d, loss

    
