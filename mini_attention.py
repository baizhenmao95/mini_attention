import os
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# 设置随机种子，保证每次实验结果可复现（非常重要）
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 核心配置类：定义模型的所有关键超参数
class Config:
    def __init__(self):
        # ------------------- 数据相关 -------------------
        # 数据集文件路径 (后续请将你的txt文件放在同目录下并修改此处)
        self.data_path = 'data/three_body_part1.txt'
        # self.data_path = 'input.txt'
        # 一次训练取多少个样本
        self.batch_size = 32       
        # 序列最大长度 (上下文窗口大小)，即模型一次看多少个字
        self.seq_len = 64          
        
        # ------------------- 模型结构相关 -------------------
        # 词嵌入维度 (每个字用一个多少维的向量表示)，最小模型设 128 即可
        self.d_model = 128         
        # 注意力头数 (本次手写纯单头，设为1)
        self.n_heads = 1           
        # 前馈网络隐藏层维度
        self.d_ff = 256            
        
        # ------------------- 训练相关 -------------------
        # 学习率
        self.learning_rate = 0.001
        # 训练轮数
        self.epochs = 50           
        # 打印日志的间隔
        self.print_interval = 10   
        # 保存模型的路径
        self.save_path = 'mini_model.pt' 
        
        # 设备配置 (有GPU则用GPU，无GPU用CPU)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------- 1. 字符级词表类 -------------------
class CharVocab:
    def __init__(self, text):
        """
        初始化词表
        :param text: 原始文本字符串
        """
        self.chars = sorted(list(set(text)))
        self.char2idx = { char: idx for idx, char in enumerate(self.chars) }
        self.idx2char = { idx: char for idx, char in enumerate(self.chars) }
        self.vocab_size = len(self.chars)   # 记录词表大小，这是模型 Embedding 层需要的参数

        print(f"词表构建完成，共有字符: {self.vocab_size} 个")

# ------------------- 2. 文本数据集类 (继承自 torch.utils.data.Dataset) -------------------
class TextDataset(Dataset):
    def __init__(self, text, vocab, seq_len):
        """
        处理文本，生成训练样本
        :param text: 原始文本字符串
        :param vocab: CharVocab 实例
        :param seq_len: 序列长度 (滑动窗口大小)
        """
        self.vocab = vocab
        self.seq_len = seq_len
        # 将整个文本转换成数字索引列表
        # 例如: "我爱AI" -> [10, 20, 5, 6]
        self.encoded = [self.vocab.char2idx[c]  for c in text]
    
    def __len__(self):
        """
        返回数据集的总样本数
        总长度 = 文本总长度 - 序列长度
        """
        return len(self.encoded) - self.seq_len

    def __getitem__(self, idx):
        """
        根据索引 idx 获取一个训练样本
        逻辑：取从 idx 开始的 seq_len 个字作为输入，取从 idx+1 开始的 seq_len 个字作为目标
        """
        # 输入序列 (Decoder Input)
        input_seq = self.encoded[idx : idx + self.seq_len]

        # 目标序列 (Target, 用于计算 Loss)(注意：目标就是输入向右移动一位)
        target_seq = self.encoded[idx + 1 : idx + self.seq_len + 1]

        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)

# ------------------- 3. 数据预处理与加载函数 (测试用) -------------------
def prepare_data(config):
    """
    封装数据加载逻辑
    """
    # A. 读取文本文件
    # 为了防止文件不存在报错，这里加个判断
    if not os.path.exists(config.data_path):
        print(f"警告：未找到文件 {config.data_path}，请确保同级目录下有该文件！")
        # 这里为了测试，如果没文件，造一点假数据
        dummy_text = "这是一个测试数据。为了验证模型能否正常工作，我们需要一段稍微长一点的文本。" * 100
        text = dummy_text
    else:
        with open(config.data_path, 'r', encoding='utf-8') as f:
        # with open(config.data_path, 'r', encoding='gbk') as f:
            text = f.read()
    print(f"原始文本长度: {len(text)} 个字符")

    # B. 构建词表
    vocab = CharVocab(text)
    config.vocab_size = vocab.vocab_size # 动态更新配置中的词表大小

    # C. 构建数据集
    dataset = TextDataset(text, vocab, config.seq_len)

    # D. 构建 DataLoader
    # shuffle=True 表示每个 epoch 打乱样本顺序，让模型学得更泛化（虽然我们要过拟合，但打乱是常规操作）
    # drop_last=True 如果最后剩下的数据不足一个 batch，就扔掉，防止维度报错
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)

    return dataloader, vocab

# ------------------- 辅助函数：生成因果掩码 -------------------
def generate_square_subsequent_mask(sz):
    """
    生成一个上三角矩阵，用于遮挡未来信息
    sz: 序列长度
    """
    # 生成一个 sz x sz 的全1矩阵
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask_10_10 = mask[:10,:10]
    print("mask_10_10 bf: \n", mask_10_10)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    mask_10_10 = mask[:10,:10]
    print("mask_10_10 af: \n", mask_10_10)
    return mask

# ------------------- 核心类：Self-Attention 层 -------------------
class SelfAttention(nn.Module):
    def __init__(self, d_model):
        """
        初始化自注意力层
        :param d_model: 模型的维度 (向量长度)
        """
        super(SelfAttention, self).__init__()
        self.d_model = d_model

        # 1. 定义 Q, K, V 的线性投影层
        # 注意：这里是单头注意力，所以输出维度直接等于 d_model
        # 如果是多头，这里会拆分成多个头
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
    
    def forward(self, x, mask=None):
        """
        前向传播
        :param x: 输入张量, shape [batch_size, seq_len, d_model]
        :param mask: 掩码张量, shape [seq_len, seq_len]
        :return: Attention 输出, shape [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # ------------------- 步骤 1: 线性投影生成 Q, K, V -------------------
        # x -> Q, K, V
        # 形状保持不变: [batch_size, seq_len, d_model]
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)

        scores = torch.matmul(Q, K.transpose(-2, -1))

        # ------------------- 步骤 3: 缩放 -------------------
        # 除以 sqrt(d_k) 防止梯度饱和
        scores = scores / math.sqrt(d_model)

        # ------------------- 步骤 4: Mask 掩码处理 -------------------
        # 如果传入了 mask (通常在训练时需要)
        if mask is not None:
            # masked_fill: 将 mask 中为 -inf 的位置，把 score 替换为 -inf
            # 这样在 softmax 后，这些位置的权重就会变成 0
            # 注意维度广播：mask 是 [seq_len, seq_len]，会自动广播到 [batch, seq_len, seq_len]
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))















# 实例化配置对象，供后续使用
config = Config()
print(f"运行环境准备就绪，当前使用设备: {config.device}")

dataloader, vocab = prepare_data(config)

# 从 DataLoader 中取出一个 batch 看看形状
inputs, targets = next(iter(dataloader))

print(f"\n数据加载测试成功！")
print(f"Input shape: {inputs.shape}")  # 应该是 [32, 64]
print(f"Target shape: {targets.shape}") # 应该是 [32, 64]
print(f"Input 示例 (前5个数字): {inputs[0][:5]}")
print(f"Target 示例 (前5个数字): {targets[0][:5]}")
