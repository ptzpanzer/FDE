# WC用偏心率加权

import json
import os

import copy
import math

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch_geometric.nn.models import GraphSAGE
from torch_geometric.nn.conv import GATConv, GATv2Conv

import support_functions


required_settings = {
    # run_mode
    "debug": None,
    
    # wandb settings
    "agent_id": None,

    # HPC settings
    "job_id": None,
    "coffer_slot": None,

    # Dataset settings
    "dataset": None,
    "fold": None,
    "holdout": None,

    # Model settings
    "model": "FEGSAGE",
    'trans_embedding_dim': 64,
    'num_trans_head': 2,
    'num_trans_layers': 2,
    'trans_dropout': 0.1,
    'k': 15,
    'conv_dim': 256,
    'p': 0.0, 

    # Training settings
    'seed': 1,
    'full_batch': 64,
    'real_batch': 32,
    'epoch': 100,
    'nn_lr': 1e-3,
    'es_mindelta': 0.0,
    'es_endure': 3,
}


def padded_seq_to_vectors(padded_seq, logger):
    # Get the actual lengths of each sequence in the batch
    actual_lengths = logger.int()
    # Step 1: Form the first tensor containing all actual elements from the batch
    mask = torch.arange(padded_seq.size(1), device=padded_seq.device) < actual_lengths.view(-1, 1)
    tensor1 = torch.masked_select(padded_seq, mask.unsqueeze(-1)).view(-1, padded_seq.size(-1))
    # Step 2: Form the second tensor to record which row each element comes from
    tensor2 = torch.repeat_interleave(torch.arange(padded_seq.size(0), device=padded_seq.device), actual_lengths)
    return tensor1, tensor2


def vectors_to_padded_seq_fast(tensor1, tensor2, max_length):
    # Dimensionality of the token representations
    batch_size = tensor2.max() + 1
    dim = tensor1.size(1)
    # Initialize the output tensor A with zeros
    A = torch.zeros((batch_size, max_length, dim), dtype=tensor1.dtype, device=tensor1.device)
    # Compute the number of tokens in each batch
    batch_counts = tensor2.bincount()
    for i in range(batch_size):
        batch_mask = tensor2 == i
        batch_values = tensor1[batch_mask]
        A[i, :len(batch_values), :] = batch_values
    return A, batch_counts


def extract_first_element_per_batch(tensor1, tensor2):
    # Get the unique batch indices from tensor2
    unique_batch_indices = torch.unique(tensor2)
    # Initialize a list to store the first elements of each batch item
    first_elements = []
    # Iterate through each unique batch index
    for batch_idx in unique_batch_indices:
        # Find the first occurrence of the batch index in tensor2
        first_occurrence = torch.nonzero(tensor2 == batch_idx, as_tuple=False)[0, 0]
        # Extract the first element from tensor1 and append it to the list
        first_element = tensor1[first_occurrence]
        first_elements.append(first_element)
    # Convert the list to a tensor
    result = torch.stack(first_elements, dim=0)
    return result


class NewGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

    
class FeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout):
        super().__init__() 
        self.linear_1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(dim_feedforward, d_model)
    
    def forward(self, x):
        x = self.dropout(NewGELU()(self.linear_1(x)))
        x = self.linear_2(x)
        return x


class Norm(nn.Module):
    def __init__(self, d_model, eps = 1e-6):
        super().__init__()
        self.size = d_model
        self.eps = eps
        
        # create two learnable parameters to calibrate normalisation
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
    
    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm


def attention(q, k, v, d_k, mask, dropout):
    scores = torch.matmul(q, k.transpose(-2, -1)) /  math.sqrt(d_k)

    # print(scores.size())
    # print(mask.size())
    
    if mask is not None:
        mask = mask.unsqueeze(1)
        scores = scores.masked_fill(mask == 0, -1e9)
    scores = F.softmax(scores, dim=-1)
    if dropout is not None:
        scores = dropout(scores)
    output = torch.matmul(scores, v)
    
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout, k_mode):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model
        self.h = nhead
        self.k_mode = k_mode
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model + k_mode, d_model)

        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(nhead * d_model, d_model)
    
    def forward(self, q, k, v, mask):
        bs = q.size(0)
        # perform linear operation and split into N heads
        k = self.k_linear(k).unsqueeze(-2).repeat(1, 1, self.h, 1)
        q = self.q_linear(q).unsqueeze(-2).repeat(1, 1, self.h, 1)
        v = self.v_linear(v).unsqueeze(-2).repeat(1, 1, self.h, 1)
        # transpose to get dimensions bs * N * sl * d_model
        k = k.transpose(1,2)
        q = q.transpose(1,2)
        v = v.transpose(1,2)
        # calculate attention using function we will define next
        scores = attention(q, k, v, self.d_k, mask, self.dropout)
        # concatenate heads and put through final linear layer
        concat = scores.transpose(1,2).contiguous().view(bs, -1, self.h * self.d_model)
        output = self.out(concat)
    
        return output


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, k_mode):
        super().__init__()
        self.k_mode = k_mode
        
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

        self.attn = MultiHeadAttention(d_model, nhead, dropout, k_mode)

        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        
    def forward(self, x, env, mask):
        x2 = self.norm_1(x)
        # x2 = x
        
        # if env is not None:
        #     print(f"x2: {x2.size()}")
        #     print(f"env: {env.size()}")
        #     print(f"cb: {torch.concat([x2, env.unsqueeze(1).repeat(1, x2.size(1), 1)], dim=2).size()}")
        
        if self.k_mode == 0:
            x = x + self.dropout_1(self.attn(x2, x2, x2, mask))
        else:
            x = x + self.dropout_1(self.attn(x2, torch.concat([x2, env.unsqueeze(1).repeat(1, x2.size(1), 1)], dim=2), x2, mask))
        
        x2 = self.norm_2(x)
        # x2 = x
        x = x + self.dropout_2(self.ff(x2))
        return x


def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class Encoder(nn.Module):
    def __init__(self, d_model, nhead, num_encoder_layers, dim_feedforward, dropout, k_mode):
        super().__init__()
        self.num_encoder_layers = num_encoder_layers
        self.layers = get_clones(EncoderLayer(d_model, nhead, dim_feedforward, dropout, k_mode), num_encoder_layers)
        self.norm = Norm(d_model)
        
    def forward(self, src, env, mask):
        for i in range(self.num_encoder_layers):
            src = self.layers[i](src, env, mask)
        return self.norm(src)
        # return src


def length_to_mask(lengths, total_len, device):
    max_len = total_len
    mask = torch.arange(max_len).expand(lengths.shape[0], max_len).to(device) < lengths.unsqueeze(1)
    return mask.unsqueeze(-2)


# Returns the closest number that is a power of 2 to the given real number x
def closest_power_of_2(x):
    return 2 ** round(math.log2(x))


# Returns a list of n numbers that are evenly spaced between a and b.
def evenly_spaced_numbers(a, b, n):
    if n == 1:
        return [(a+b)/2]
    step = (b-a)/(n-1)
    return [a + i*step for i in range(n)]
    
    
# generate a V-shape MLP as torch.nn.Sequential given input_size, output_xibnsize, and layer_count(only linear layer counted)
def generate_sequential(a, b, n, p):
    layer_sizes = evenly_spaced_numbers(a, b, n)
    layer_sizes = [int(layer_sizes[0])] + [int(closest_power_of_2(x)) for x in layer_sizes[1:-1]] + [int(layer_sizes[-1])]
    
    layers = []
    for i in range(n-1):
        layers.append(torch.nn.Linear(layer_sizes[i], layer_sizes[i+1]))
        if i == 0:
            layers.append(NewGELU())
        elif 0 < i < n-2:
            layers.append(NewGELU())
            # layers.append(torch.nn.Dropout(p))
    
    model = torch.nn.Sequential(*layers)
    return model


def create_mat_masks(batch_size, padded_length, real_sizes, p):
    mat_mask = torch.zeros(batch_size, padded_length, padded_length, dtype=torch.bool)
    for i in range(batch_size):
        real_size = real_sizes[i].item()
        mat_mask[i, :real_size, :real_size] = True
    return mat_mask


def lr_schedule(epoch):
    warmup_steps = 1000
    if epoch < warmup_steps:
        return float(epoch) / float(warmup_steps)
    else:
        return 1.0


def alarm(t, name):
    if torch.isinf(t).any():
        print(f"INF detected in {name}")
    if torch.isnan(t).any():
        print(f"NAN detected in {name}")


class Graph_Learner(nn.Module):
    def __init__(self, settings, device, dim):
        super(Graph_Learner, self).__init__()

        self.settings = settings
        self.device = device

        origin_path = f"./Datasets/{settings['dataset']}/"
        with open(origin_path + f'meta_data.json', 'r') as f:
            self.dataset_info = json.load(f)

        dim_c = len(list(self.dataset_info["eu_col"].keys()))

        self.token_embedding_layer = torch.nn.Linear(dim + settings['trans_embedding_dim'] + dim_c, settings['trans_embedding_dim']).to(self.device)

        self.sim = generate_sequential(2 * settings['trans_embedding_dim'], settings['trans_embedding_dim'], 3, 0.0).to(self.device)
        self.d = torch.nn.Dropout(0.5).to(self.device)

    def drain_sparse_d(self, mat, inf_mask, input_lenths):
        batch_size = mat.size(0)
        max_length = mat.size(1)
        attr_dim = mat.size(3)

        row_indices = torch.arange(max_length).unsqueeze(1).expand(max_length, max_length).to(self.device)
        col_indices = torch.arange(max_length).unsqueeze(0).expand(max_length, max_length).to(self.device)
        coord_matrix = torch.stack((row_indices, col_indices), dim=-1)
        coord_matrix = coord_matrix.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        cum_sum = torch.cumsum(input_lenths.unsqueeze(1), dim=0)
        cum_sum_shifted = torch.cat([torch.zeros_like(cum_sum[:1]), cum_sum[:-1]], dim=0).repeat(1, 2).unsqueeze(1).unsqueeze(1)
        
        coord_matrix_in_batch = coord_matrix + cum_sum_shifted
        
        edge_index = coord_matrix_in_batch[inf_mask].transpose(0, 1)
        edge_weight = mat[inf_mask]

        return edge_index, edge_weight

    def forward(self, we, wc, c, input_lenths, attention_mask, mat_mask):
        tokens = self.token_embedding_layer(torch.cat([we, wc, c], dim=-1))

        tokens_i = tokens.unsqueeze(2).expand(tokens.size(0), tokens.size(1), tokens.size(1), tokens.size(2))
        tokens_j = tokens.unsqueeze(1).expand(tokens.size(0), tokens.size(1), tokens.size(1), tokens.size(2))
        token_pairs = torch.cat((tokens_i, tokens_j), dim=-1)

        adj = self.sim(token_pairs)

        # no outsider
        adj[~mat_mask] = float('-inf')
        # # # no virtual pollute (不需要这一项，因为现在virtual node存在意义（收集了整个序列的情报）)
        # # adj_masker[:, 0, :] = float('-inf')
        # no self loop （GAT有Residual可以学习本地影响，GSL不应该再干扰它）
        cor_indices = torch.arange(we.size(1))
        adj[:, cor_indices, cor_indices] = float('-inf')

        inf_mask = adj != float('-inf')
        inf_mask = inf_mask[:, :, :, 0]

        # sparse branch
        edge_index, edge_weight = self.drain_sparse_d(adj, inf_mask, input_lenths)
        edge_weight = self.d(edge_weight)

        return edge_index, edge_weight


class INTP_Layer(nn.Module):
    def __init__(self, settings, device, dim):
        super(INTP_Layer, self).__init__()

        self.settings = settings
        self.device = device

        origin_path = f"./Datasets/{settings['dataset']}/"
        with open(origin_path + f'meta_data.json', 'r') as f:
            self.dataset_info = json.load(f)

        self.ngpu = torch.cuda.device_count()
        if self.ngpu <= 1:
            self.mean_e = torch.full((1, ), 0.0, device=self.device)
            self.std_e = torch.full((1, ), 1.0, device=self.device)
        else:
            self.mean_es = {}
            self.std_es = {}
            for i in range(self.ngpu):
                self.mean_es[f'cuda:{i}'] = torch.full((1, ), 0.0, device=f'cuda:{i}')
                self.std_es[f'cuda:{i}'] = torch.full((1, ), 1.0, device=f'cuda:{i}')

        self.c_emb = generate_sequential(1, settings['trans_embedding_dim'], 3, 0.0).to(self.device)

        self.graph_learner = Graph_Learner(settings, device, dim)
        self.gnn_layer = GATv2Conv(in_channels=dim, out_channels=settings['conv_dim'], edge_dim=settings['trans_embedding_dim'], add_self_loops=False, residual=True).to(self.device)

    # def log_prob(self, mu, std, value):
    #     # compute the variance
    #     var = (std ** 2)
    #     log_scale = std.log()
    #     return -((value - mu) ** 2) / (2 * var) - log_scale - math.log(math.sqrt(2 * math.pi))

    def prob(self, mu, std, value):
        var = (std ** 2)
        return (torch.exp(-0.5 * ((value - mu) ** 2) / var)) / (torch.sqrt(2 * torch.pi * var))
        
    def forward(self, inputs, coords, cc, input_lenths, attention_mask, mat_mask, valid_mask):
        # get env gate possiblity signal
        d = str(inputs.device)
        if self.ngpu <= 1:
            mean_e = self.mean_e
            std_e = self.std_e
        else:
            mean_e = self.mean_es[d]
            std_e = self.std_es[d]
        prob_e = self.prob(mean_e, std_e, inputs)
        prob_max = self.prob(mean_e, std_e, mean_e)
        # 最小化prob_max-prob_e就是最大化序列的总概率
        prob_e_inv = (prob_max - prob_e) / prob_max

        # get coord gate possiblity signal
        c_emb = self.c_emb(cc)
        prob_c = self.prob(mean_e, std_e, c_emb)
        # 最小化prob_max-prob_c就是最大化序列的总概率
        prob_c_inv = (prob_max - prob_c) / prob_max

        # prob_e越大，权重越大，意思是在env上，模型更喜欢频率高的权重
        we = prob_e / prob_max
        # prob_c越大，权重越大，意思是在env上，模型更喜欢频率高的权重
        wc = prob_c / prob_max
        
        # 准备掩码过的总概率密度，用于计算loss
        prob_e_inv[valid_mask] = 0.0
        prob_e_inv_cut, _ = padded_seq_to_vectors(prob_e_inv, input_lenths)
        prob_c_inv[valid_mask] = 0.0
        prob_c_inv_cut, _ = padded_seq_to_vectors(prob_c_inv, input_lenths)

        # 计算第一层使用的邻接矩阵
        edge_index_m, edge_weight_m = self.graph_learner(we, wc, coords, input_lenths, attention_mask, mat_mask)

        # 进行第一层消息传递，输入最好不要再带coords（都交给GSL）
        i_emb = inputs
        x_l, indexer = padded_seq_to_vectors(i_emb, input_lenths)
        h = self.gnn_layer(x=x_l, edge_index=edge_index_m, edge_attr=edge_weight_m)

        return h, indexer, prob_e_inv_cut, prob_c_inv_cut
        

class INTP_Model(nn.Module):
    """
        GCN
    """
    def __init__(self, settings, device):
        super(INTP_Model, self).__init__()

        self.settings = settings
        self.device = device

        origin_path = f"./Datasets/{settings['dataset']}/"
        with open(origin_path + f'meta_data.json', 'r') as f:
            self.dataset_info = json.load(f)

        self.pg_input_embedding_layer = torch.nn.Linear(len(self.dataset_info["op_dic"]) + len(list(self.dataset_info["non_eu_col"].keys())) + len(list(self.dataset_info["eu_col"].keys())), settings['trans_embedding_dim']).to(self.device)
        self.pg_transformer = Encoder(
            d_model=settings['trans_embedding_dim'], nhead=settings['num_trans_head'], num_encoder_layers=settings['num_trans_layers'], 
            dim_feedforward=2 * settings['trans_embedding_dim'], dropout=settings['trans_dropout'], k_mode=0
        ).to(self.device)
        self.f_emb = generate_sequential(len(self.dataset_info["op_dic"]) + len(list(self.dataset_info["non_eu_col"].keys())), settings['trans_embedding_dim'], 4, 0.0).to(self.device)

        self.L1 = INTP_Layer(settings, device, settings['trans_embedding_dim'])
        self.d_h0 = torch.nn.Dropout(0.1).to(self.device)
        
        self.L2 = INTP_Layer(settings, device, settings['conv_dim'])
        self.d_h1 = torch.nn.Dropout(0.1).to(self.device)

        self.output = generate_sequential(settings['conv_dim'], 1, 4, 0.0).to(self.device)
        
        # init weights
        for p in self.parameters():
            if p.dim() > 1:
                torch.nn.init.kaiming_normal_(p)

        # self.optimizer = torch.optim.Adam(self.parameters(), weight_decay=1e-6, lr=settings['nn_lr'])
        self.optimizer = torch.optim.Adam(self.parameters(), lr=settings['nn_lr'])
        self.scheduler = None

    def forward(self, batch):
        inputs, coords, targets, cc, input_lenths = batch

        # 组装第0层的输入
        # 首先，用pg_transformer产生伪节点的env_embedding
        attention_mask = length_to_mask(input_lenths, inputs.size(1), self.device)
        mat_mask = create_mat_masks(inputs.size(0), inputs.size(1), input_lenths, self.settings['p'])
        valid_mask = ~attention_mask.squeeze(1)

        pg_emb = self.pg_input_embedding_layer(torch.cat([inputs, coords], dim=-1))
        pg_token = self.pg_transformer(pg_emb, None, attention_mask)[:, 0:1, :]

        # 然后，生成已知节点的env_embedding，拼装成完整的env_embedding
        env_emb = self.f_emb(inputs[:, 1:, :])
        env_emb = torch.cat([pg_token, env_emb], dim=1)

        # 投入第一层计算
        h0, indexer, prob_e_inv_cut_h0, prob_c_inv_cut_h0 = self.L1(env_emb, coords, cc, input_lenths, attention_mask, mat_mask, valid_mask)
        h0 = self.d_h0(h0)
        
        # 将h0重建为原始格式投入下一层计算
        h0_mat, _ = vectors_to_padded_seq_fast(h0, indexer, inputs.size(1))
        
        gnn_output, _, prob_e_inv_cut_h1, prob_c_inv_cut_h1 = self.L2(h0_mat, coords, cc, input_lenths, attention_mask, mat_mask, valid_mask)

        gnn_output_head = extract_first_element_per_batch(gnn_output, indexer)
        gnn_output_head = self.d_h1(gnn_output_head)
        output_head = self.output(gnn_output_head)

        y_l, _ = padded_seq_to_vectors(targets, input_lenths)
        target_head = extract_first_element_per_batch(y_l, indexer)

        return (output_head, prob_e_inv_cut_h0, prob_c_inv_cut_h0, prob_e_inv_cut_h1, prob_c_inv_cut_h1), target_head

    def loss_func(self, model_output, target_head):
        output_head, prob_e_inv_cut_h0, prob_c_inv_cut_h0, prob_e_inv_cut_h1, prob_c_inv_cut_h1 = model_output

        rec_loss = torch.nn.L1Loss()(output_head, target_head)
        pos_loss = (prob_e_inv_cut_h0.mean() + prob_c_inv_cut_h0.mean() + prob_e_inv_cut_h1.mean() + prob_c_inv_cut_h1.mean()) / 4

        loss = rec_loss + pos_loss

        return loss, output_head, target_head
