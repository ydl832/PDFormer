import torch
import torch.nn as nn
import math

class Temporal_Compress(nn.Module):
    def __init__(self,
                 D_in,
                 D_out,
                 kernel_size,
                 stride=2,
                 dropout=0,
                 bias=True):
        super(Temporal_Compress, self).__init__()
        pad = int((kernel_size - 1) / 2)
        
        #print("Pad Temporal ", pad)
        self.conv = nn.Conv1d(
            D_in,
            D_out,
            kernel_size = kernel_size,
            padding = pad,
            stride = stride,
            bias = bias)
     
        self.bn = nn.BatchNorm1d(D_out)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout, inplace=False)

        # initialize
        conv_init(self.conv)

    def forward(self, x):
        
        x = self.dropout(x)
        x = self.relu(self.bn(self.conv(x)))
        return x


def conv_init(module):
    # he_normal
    n = module.out_channels
    for k in module.kernel_size:
        n = n*k
    module.weight.data.normal_(0, math.sqrt(2. / n))


class InputProcess(nn.Module):
    def __init__(self, input1_dim, input2_dim, out_dim, kernel_size, stride, dropout_s, dropout_d, bias=True):
        super(InputProcess, self).__init__()
        pad = int((kernel_size - 1) / 2)

        self.conv1 = nn.Conv1d(
            input1_dim,
            out_dim,
            kernel_size = kernel_size,
            padding = pad,
            stride = stride,
            bias = bias)
        self.conv2 = nn.Conv1d(
            input2_dim,
            out_dim,
            kernel_size = kernel_size,
            padding = pad,
            stride = stride,
            bias = bias)

        self.bn = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout1 = nn.Dropout(dropout_s, inplace=False)
        self.dropout2 = nn.Dropout(dropout_d, inplace=False)
        
        conv_init(self.conv1)
        conv_init(self.conv2)
        
    def forward(self, pose_features, dino_features):
    
        x1, x2 = self.dropout1(pose_features), self.dropout2(dino_features)
        tokens_pose = self.relu(self.bn(self.conv1(x1)))
        tokens_dino = self.relu(self.bn2(self.conv2(x2)))
        #tokens_dino = self.relu(self.bn2(self.conv2(self.dropout2(x2))))

        return tokens_pose, tokens_dino


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.1):
        super(EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Linear(ff_hidden_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attention(x,x,x)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x

class Self_EncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.1):
        super(Self_EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Linear(ff_hidden_dim, embed_dim)
        )
        
    def forward(self, x):
        attn_output, _ = self.attention(x,x,x)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        #x = x + self.dropout(ffn_output)
        return x
        
class Cross_EncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.1):
        super(Cross_EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Linear(ff_hidden_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x1, x2):
        attn_output, _ = self.attention(x1, x2, x2)
        x1 = self.norm1(x1 + self.dropout(attn_output))
        ffn_output = self.ffn(x1)
        x1 = x1 + self.dropout(ffn_output)
        return x1

class JointAttention(nn.Module):
    def __init__(self, input_dim, num_layers, num_heads, ff_hidden_dim, dropout):
        super(JointAttention, self).__init__()
        self.class_token = nn.Parameter(torch.zeros(1, 1, input_dim))
        self.register_token = nn.Parameter(torch.zeros(1, 0, input_dim))
        #self.simi_token = nn.Parameter(torch.zeros(1, 1, input_dim))
#        self.class_token2 = nn.Parameter(torch.zeros(1, 1, input_dim//2))
        #self.pos_embedding = nn.Parameter(torch.zeros(1, 64, input_dim))  # 32 + 3  This should be changed when the network changed  *********************************
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(embed_dim=input_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        for _ in range(num_layers)])

    def forward(self, x):            # N T C
        
        batch_size = x.size(0)
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        register_token = self.register_token.expand(batch_size, -1, -1)

#        simi_tokens = self.simi_token.expand(batch_size, -1, -1)
#        class_tokens2 = self.class_token2.expand(batch_size, -1, -1)
#        class_tokens = torch.cat((class_tokens1, class_tokens2), dim=-1)

        x = torch.cat((register_token, class_tokens, x), dim=1)  # class token
        #x = x + self.pos_embedding[:, :x.size(1), :]
        
        x = x.transpose(0, 1)  #  T   N   C

        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
        
        x = x.transpose(0, 1)  #  N T C
#        x_fe = x.transpose(0, 1)[:, 1:, :]  # feature embedding

        return x
              
class SelfAttention(nn.Module):
    def __init__(self, input_dim, num_layers, num_heads, ff_hidden_dim, dropout):
        super(SelfAttention, self).__init__()
        #self.class_token = nn.Parameter(torch.zeros(1, 1, input_dim))
        #self.class_token2 = nn.Parameter(torch.zeros(1, 1, input_dim))
        #self.pos_embedding = nn.Parameter(torch.zeros(1, 63, input_dim))  
        self.encoder_blocks = nn.ModuleList([
            Self_EncoderBlock(embed_dim=input_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        for _ in range(num_layers)])

    def forward(self, x):            # N T C
        
        batch_size = x.size(0)
        #class_tokens = self.class_token.expand(batch_size, -1, -1)
        #class_tokens = self.class_token.expand(batch_size, -1, -1)
        #x = torch.cat((class_tokens, x), dim=1)  # class token  
        #x = x + self.pos_embedding[:, :x.size(1), :]
        x = x.transpose(0, 1)  # [sequence_length, batch_size, feature_dim]     T  N  C

        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
        
        x = x.transpose(0, 1)  # N T C
        #x_fe = x.transpose(0, 1)[:, 1:, :]  # feature embedding

        return x[:, 0, :], x[:, 1:, :]

class CrossAttention(nn.Module):
    def __init__(self, input_dim, num_layers, num_heads, ff_hidden_dim, dropout):
        super(CrossAttention, self).__init__()
        
        #self.class_token = nn.Parameter(torch.zeros(1, 1, input_dim))
        #self.pos_embedding = nn.Parameter(torch.zeros(1, 64, input_dim))  # 32 + 3  This should be changed when the network changed  *********************************
        self.encoder_blocks = nn.ModuleList([
            Cross_EncoderBlock(embed_dim=input_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        for _ in range(num_layers)])

    def forward(self, x1, x2):
        batch_size = x1.size(0)

        #class_tokens = self.class_token.expand(batch_size, -1, -1)
        #x1 = torch.cat((class_tokens, x1), dim=1)  # class token
        #x1 = x1 + self.pos_embedding[:, :x1.size(1), :]
        
        x1 = x1.transpose(0, 1)  # [sequence_length, batch_size, feature_dim]   T   N   C
        x2 = x2.transpose(0, 1)
        
        for encoder_block in self.encoder_blocks:
            x1 = encoder_block(x1, x2)
        
        x1 = x1.transpose(0, 1)   # N  T  C
        
        x_t = x1[:, 0, :]  # class token
        #x_simi = x1[:, 1, :]  # similarity token
        x_fe = x1[:, 1:, :]  # feature embedding
        
        return x_t, x_fe


class Hybrid_Block(nn.Module):
    def __init__(self, input_dim, num_layers, num_class, num_heads, ff_hidden_dim, dropout, out_channel, kernel_size, stride):
        super(Hybrid_Block, self).__init__()
        
        self.self_attn_h = JointAttention(input_dim=input_dim*2, num_layers=num_layers, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim*2, dropout=dropout)
        
        self.self_attn_s = SelfAttention(input_dim=input_dim, num_layers=num_layers, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        
        self.self_attn_d = SelfAttention(input_dim=input_dim, num_layers=num_layers, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        
#        self.cross_attn_s = CrossAttention(input_dim=input_dim, num_layers=num_layers, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
#        self.cross_attn_d = CrossAttention(input_dim=input_dim, num_layers=num_layers, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, dropout=dropout)
        
        self.fc1 = nn.Linear(input_dim, num_class)
        self.fc2 = nn.Linear(input_dim, num_class)
        self.fc3 = nn.Linear(input_dim, num_class*4)
        self.fc4 = nn.Linear(input_dim, num_class*4)
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(0.2)
        
        self.compres1 = Temporal_Compress(
                out_channel,
                out_channel,
                kernel_size=kernel_size,
                dropout=dropout,
                stride=stride)
        self.compres2 = Temporal_Compress(
                out_channel,
                out_channel,
                kernel_size=kernel_size,
                dropout=dropout,
                stride=stride)

    def forward(self, x1, x2):
        # Self-Attention
        x1, x2 = self.norm1(x1), self.norm2(x2)  # N T C
        x1, x2 = x1.permute(0, 2, 1), x2.permute(0, 2, 1) # N C T
        
        x1 = self.compres1(x1)  
        x2 = self.compres2(x2)                # N C T
        x = torch.cat([x1, x2], dim=1)        # N 2C T
        x = x.permute(0,2,1)

        x = self.self_attn_h(x)               # N T 2C

        x_s, x_d = torch.chunk(x, 2, dim=-1)  # N T C
        

        # Self-Attention
        f_s, fe_cs = self.self_attn_s(x_s)
        f_d, fe_cd = self.self_attn_d(x_d)     # N T C

        t_s = self.fc1(f_s)
        t_d = self.fc2(f_d)
        
        f_s = self.fc3(f_s)
        f_d = self.fc4(f_d)
        feature = torch.cat((f_s, f_d), dim=1)
  
        
        return t_s, t_d, feature, fe_cs, fe_cd
        
def min_max_normalize_features(features):

    min_val = torch.amin(features, dim=(0, 1), keepdim=True)  # Shape: (1, 1, channels)
    max_val = torch.amax(features, dim=(0, 1), keepdim=True)
    normalized_features = (features - min_val) / (max_val - min_val + 1e-8)
    return normalized_features


class MSHA(nn.Module):
    def __init__(self, num_scales, num_layers, num_class, input1_dim, input2_dim, input_dim, out_channel, kernel_size, stride):
        super(MSHA, self).__init__()
        
        self.num_scales = num_scales
        #self.encoder_block = Hybrid_Block(input_dim=input_dim, num_layers=num_layers, num_heads=4, ff_hidden_dim = input_dim*2, dropout=0.2, out_channel=out_channel, kernel_size=kernel_size)
        self.encoder_block = nn.ModuleList([Hybrid_Block(input_dim=input_dim, num_layers=num_layers, num_class= num_class, num_heads=4, ff_hidden_dim = input_dim*2, dropout=0.3, out_channel=out_channel,kernel_size=kernel_size[i],stride=stride[i]) for i in range(num_scales)])
        self.input_process = InputProcess(input1_dim=input1_dim, input2_dim = input2_dim, out_dim = out_channel, kernel_size=kernel_size[0], stride=1, dropout_s=0.4, dropout_d=0.4)
        self.fc1 = nn.Linear(num_scales*num_class, num_class)
        self.fc2 = nn.Linear(num_scales*num_class, num_class)

    def forward(self, x1, x2):

        N, C, T, V, M = x1.size()
        #x1 = x1[:,:2,:,:,:]
        
        x1 = x1.permute(0, 4, 1, 3, 2).contiguous().view(N * M, C*V, T)
        # N T C

        x1 = x1[:,:,:T]
        x2 = x2[:,:T,:]
        x2 = min_max_normalize_features(x2)

        x2 = x2.permute(0,2,1)
        
        x1, x2 = self.input_process(x1, x2)                        # N   C   T
        x1, x2 = x1.permute(0,2,1), x2.permute(0,2,1)              # N   T   C

        tokens_s = []
        tokens_d = []
        feature_s = []
        feature_d = []

        for i in range(self.num_scales):
            t_s, t_d, feature, x1, x2 = self.encoder_block[i](x1, x2)
            tokens_s.append(t_s)
            tokens_d.append(t_d)
            feature_s.append(feature)
            #feature_d.append(f_d)

        tokens_s = torch.cat(tokens_s, dim=1)  # concatenate token_s
        tokens_d = torch.cat(tokens_d, dim=1) 
        
        token_s = self.fc1(tokens_s)
        token_d = self.fc2(tokens_d)
        #tokens = torch.cat((tokens_s, tokens_d), dim=1)
        #tokens = self.fc1(tokens)
        return token_s, token_d, feature_s
