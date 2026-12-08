import torch
import clip
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """软标签交叉熵损失函数"""
    
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        """计算软标签交叉熵损失
        
        Args:
            preds: 预测logits [batch_size, num_classes]
            targets: 软标签 [batch_size, num_classes]
            
        Returns:
            loss: 平均损失值
        """
        log_probs = F.log_softmax(preds, dim=1)
        loss = -torch.sum(targets * log_probs, dim=1)
        return torch.mean(loss)


class CrossEntropyLossHard(nn.Module):
    """硬标签交叉熵损失函数"""
    
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):

        log_probs = F.log_softmax(preds, dim=1)
        target_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        loss = -torch.sum(target_one_hot * log_probs, dim=1)
        return torch.mean(loss)


class Loss_calculate(nn.Module):

    
    def __init__(self, num_class=None, num_scale=None):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 文本编码器
        #self.text_encoder = TextEncoder(num_class=num_class, num_scale=num_scale).to(self.device)
        
        # 损失函数
        self.loss_s = nn.CrossEntropyLoss().to(self.device)  # 空间特征损失
        self.loss_d = nn.CrossEntropyLoss().to(self.device)  # 动态特征损失
        #self.loss_t = nn.CrossEntropyLoss().to(self.device)  # 动态特征损失
        # 类别数量
        self.num_classes = 4
        
        # 可学习的logit scale参数 (CLIP默认值)
        init_val = torch.log(torch.tensor(1/0.07))
        self.logit_scale = nn.Parameter(init_val)
    
    def forward(self, token_s, token_d, feature_s, label):

        # 设备对齐
        hard_label = label.to(self.device).long()
        token_s, token_d = token_s.to(self.device), token_d.to(self.device)
        
        # 计算预测结果
        _, preds_s = torch.max(token_s, 1)
        _, preds_d = torch.max(token_d, 1)
        
        
        # 计算各项损失
        loss_s = self.loss_s(token_s, hard_label)      # 空间特征损失
        loss_d = self.loss_d(token_d, hard_label)      # 动态特征损失
        
        # 总损失：空间 + 动态 + 文本相似度
        total_loss = loss_s + loss_d
        
        return preds_s, preds_d, preds_d, total_loss
