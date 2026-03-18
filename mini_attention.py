import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. 环境配置与超参数预设
# ==========================================

# 设定随机种子，保证实验的可复现性（非常重要！）
# 这样我们每次运行代码，模型初始化的权重都是一样的

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# 自动选择计算设备，有 GPU 用 GPU，没有用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前计算设备: {device}")


# --- 模型超参数（先预设好，后续直接调用） ---
# 这是词向量的维度，也是模型隐藏层的维度
# 设为 128 是为了保证模型有足够的容量去记忆数据，同时计算量极小
EMBEDDING_DIM = 64 

# 上下文长度，即模型一次看多少个字
# 设为 64 适合小数据集，既能捕捉上下文，又不会让计算量爆炸
SEQ_LEN = 64       

# 学习率，对于这种小模型 Adam 优化器，0.001 是非常稳健的起点
LEARNING_RATE = 3e-3 

# 每批次训练多少样本
BATCH_SIZE = 32

# ==========================================
# 2. 数据预处理模块
# ==========================================

class TextDataset(Dataset):
    def __init__(self, file_path, seq_len):
        """
        初始化数据集：读取文本、构建词表、转为数字序列
        """
        self.seq_len = seq_len
        
        # 1. 读取文本文件
        # 使用 'utf-8' 编码防止中文乱码
        # 如果你的文件路径不同，请修改 file_path
        print(f"正在读取文本文件: {file_path} ...")
        if not os.path.exists(file_path):
            # 为了演示，如果文件不存在，我们生成一段简单的模拟文本
            print("警告：未找到文件，生成模拟数据用于演示...")
            text = "这是一个用于测试的模拟文本。" * 1000 
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        # print("前 100 个字: ", text[:100])

        # 2. 构建字符级词表
        # 获取文本中所有不重复的字符
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars) # 词表大小，这对后续 Embedding 层至关重要
        print(f"词表大小: {self.vocab_size} (即模型认识的字数)")

        # 3. 构建映射字典
        # char2idx: 字符 -> 数字索引 (例如: '你' -> 56)
        # idx2char: 数字索引 -> 字符 (例如: 56 -> '你')
        self.char2idx = {ch: i for i, ch in enumerate(chars)}
        self.idx2char = {i: ch for i, ch in enumerate(chars)}

        # 4. 将整个文本转换为数字序列
        self.data = [self.char2idx[ch] for ch in text]

        # 转为 PyTorch 张量
        # 数据类型必须是 long (长整型)，因为后面要作为索引送入 Embedding 层
        self.data = torch.tensor(self.data, dtype=torch.long)
        print(f"文本总字数: {len(self.data)}, 序列长度: {seq_len}")
    
    def __len__(self):
        """
        返回数据集的总样本数
        总样本数 = (总字数 - 序列长度 - 1)
        因为最后一个字没有后续的标签，所以要减去
        """
        return max(0, len(self.data) - self.seq_len - 1)
    
    def __getitem__(self, idx):
        """
        获取第 idx 个训练样本
        这是 PyTorch DataLoader 自动调用的函数
        """
        # 输入序列 X: 从 idx 开始，取 seq_len 个字
        x = self.data[idx : idx + self.seq_len]
        
        # 标签序列 Y: 从 idx+1 开始，取 seq_len 个字
        # 为什么 +1？因为我们要预测“下一个字”
        # 例如: 输入 "我爱学习"，标签则是 "爱学习P"
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        
        return x, y

# --- 实例化数据集与数据加载器 ---

# 请将此处替换为你实际的 txt 文件路径
# 如果你暂时没有数据，代码会自动生成模拟数据
file_path = "data/three_body_part1.txt" 

# 实例化数据集
dataset = TextDataset(file_path, SEQ_LEN)

# 实例化数据加载器
# shuffle=True: 每个 Epoch 都打乱数据顺序，有助于模型更好地学习
# pin_memory=True: 加速数据从 CPU 传输到 GPU
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

# 简单测试一下数据是否正确
# 取出一个 batch
x_test, y_test = next(iter(dataloader))
print(f"\n数据测试:")
print(f"输入 X 形状: {x_test.shape} (Batch_size, Seq_Len)")
print(f"标签 Y 形状: {y_test.shape} (Batch_size, Seq_Len)")
print(f"X 第一个样本前 10 个字索引: {x_test[0][:10]}")
print(f"Y 第一个样本前 10 个字索引: {y_test[0][:10]}")
# 如果 Y 是 X 左移一位，说明数据构造正确！

# ==========================================
# 3. 核心层：纯手写缩放点积自注意力
# ==========================================

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        """
        初始化自注意力层
        Args:
            embed_dim: 嵌入维度，也就是 d_model
        """
        super(SelfAttention, self).__init__()
        self.embed_dim = embed_dim

        # 1. 手写 Q, K, V 的线性映射层
        # 我们不使用复杂的封装，直接定义三个独立的线性层
        # bias=False 是 Transformer 的常规做法，此处为了极简也去掉 bias
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
    
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量，形状为 [Batch_size, Seq_Len, Embed_Dim]
        Returns:
            out: 注意力输出，形状与 x 相同
        """
        batch_size, seq_len, _ = x.size()
        
        # --- 第一步：生成 Q, K, V ---
        # 输入 x 分别通过线性层，形状保持不变: [B, S, E]
        Q = self.W_q(x) 
        K = self.W_k(x)
        V = self.W_v(x)

        # --- 第二步：计算注意力分数 ---
        # 公式核心：Q * K^T
        # Q: [B, S, E], K: [B, S, E]
        # 我们需要 K 的转置，但在 PyTorch 中维度是 [B, S, E]
        # transpose(-2, -1) 表示交换最后两个维度，变为 [B, E, S]
        # 这样 Q @ K^T 结果就是 [B, S, S]，这叫“注意力分数矩阵”
        # [B, S, E] @ [B, E, S] -> [B, S, S]
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # --- 第三步：缩放 ---
        # 除以 sqrt(d_k)，防止点积过大导致梯度消失
        # math.sqrt 返回 float，PyTorch 会自动广播处理
        scores = scores / (self.embed_dim ** 0.5)

        # --- 第四步：手写掩码 ---
        # 这是文本生成的关键！
        # 我们需要一个 [Seq_Len, Seq_Len] 的矩阵
        # 上三角为 True (代表要遮住的地方)，下三角为 False (代表可见的地方)
        # torch.triu: 取上三角矩阵
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()

        # 将 mask 为 True 的位置填充为负无穷 (-1e9 或 float('-inf'))
        # 这样在 softmax 后，这些位置的概率就会变为 0
        scores.masked_fill_(mask, float('-inf'))

        # --- 第五步：Softmax 归一化 ---
        # dim=-1 表示在最后一维 (也就是每个字对所有字的关注度) 上做归一化
        # 结果就是注意力权重矩阵，所有值在 0-1 之间，每行和为 1
        attn_weights = F.softmax(scores, dim=-1)

        # --- 第六步：加权求和 ---
        # 用权重矩阵去乘 V
        # attn_weights: [B, S, S], V: [B, S, E]
        # 结果: [B, S, E]，恢复到了输入的形状
        out = torch.matmul(attn_weights, V)

        return out

# --- 简单测试 ---
# 实例化一下看看维度是否正确
attn_layer = SelfAttention(EMBEDDING_DIM).to(device)
# 模拟一个输入 [Batch, Seq, Dim]
dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, EMBEDDING_DIM).to(device)
dummy_output = attn_layer(dummy_input)

print(f"Attention 层测试:")
print(f"输入形状: {dummy_input.shape}")
print(f"输出形状: {dummy_output.shape}")
# 输入输出形状必须完全一致，否则无法残差连接（虽然本教程移除了残差连接，但保持维度一致是好习惯）


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, seq_len):
        """
        极简文本生成模型
        Args:
            vocab_size: 词表大小（有多少个不同的字）
            embed_dim: 嵌入维度
            seq_len: 序列长度
        """
        super(MiniGPT, self).__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # 1. 词嵌入层
        # 把每个字的索引映射成一个 embed_dim 维的向量
        # 这里的参数量 = vocab_size * embed_dim
        # 例如：3000 个字 * 128 维 = 384,000 个参数
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # 2. 位置编码（极简版）
        # 这里我们采用最简单的"可学习位置编码"
        # 为每个位置（0, 1, 2, ...）学习一个 embed_dim 维的向量
        # 参数量 = seq_len * embed_dim，例如 64 * 128 = 8192
        self.pos_embedding = nn.Embedding(seq_len, embed_dim)

        # 3. 自注意力层（我们刚才手写的）
        self.attention = SelfAttention(embed_dim)

        # 4. 前馈层
        # 注意力是"找关系"，前馈层是"消化信息"
        # 我们用一个线性层 + ReLU激活 + 再接一个线性层
        # 为了极简，这里只用一层线性层 + ReLU
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),  # 先放大维度
            nn.ReLU(),                             # 非线性激活
            nn.Linear(embed_dim * 4, embed_dim)    # 再缩小回来
        )

        # 5. 输出层（预测层）
        # 把 embed_dim 维的向量映射回词表大小的分数
        # 输出维度 = vocab_size，每个位置对应一个字的分数
        self.output_layer = nn.Linear(embed_dim, vocab_size)
    
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入文本索引，形状 [Batch, Seq_Len]
        Returns:
            logits: 预测分数，形状 [Batch, Seq_Len, Vocab_Size]
        """
        batch_size, seq_len = x.size()

        # --- 第一步：生成位置索引 ---
        # torch.arange(seq_len) 生成 [0, 1, 2, ..., seq_len-1]
        # unsqueeze(0) 变成 [1, seq_len]，方便广播
        # expand 扩展成 [batch_size, seq_len]
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)

        # --- 第二步：词嵌入 + 位置嵌入 ---
        # 词嵌入：[B, S] -> [B, S, E]
        tok_emb = self.embedding(x)
        # 位置嵌入：[B, S] -> [B, S, E]
        pos_emb = self.pos_embedding(pos)
        # 相加得到最终嵌入
        # 这里体现了位置的"加性"特性：字的内容 + 字的位置
        x = tok_emb + pos_emb

        # --- 第三步：通过注意力层 ---
        # 输入 [B, S, E]，输出 [B, S, E]
        x = self.attention(x)

        # --- 第四步：通过前馈层 ---
        # 输入 [B, S, E]，输出 [B, S, E]
        x = self.feed_forward(x)

        # --- 第五步：输出层预测 ---
        # 输入 [B, S, E]，输出 [B, S, Vocab_Size]
        logits = self.output_layer(x)

        return logits


# --- 实例化模型并测试 ---
print("\n正在构建模型...")
model = MiniGPT(
    vocab_size=dataset.vocab_size,  # 词表大小
    embed_dim=EMBEDDING_DIM,        # 128
    seq_len=SEQ_LEN                 # 64
).to(device)

# 打印模型结构和参数量
print(model)

# 计算总参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n模型总参数量: {total_params:,} 个")
print(f"可训练参数量: {trainable_params:,} 个")

# 用刚才测试数据跑一次前向传播
test_logits = model(x_test.to(device))
print(f"\n模型输出测试:")
print(f"输入形状: {x_test.shape}")
print(f"输出形状: {test_logits.shape}")
print(f"预期形状: [Batch={BATCH_SIZE}, Seq={SEQ_LEN}, Vocab={dataset.vocab_size}]")

x_test_small = torch.randint(low=0, high=1000, size=(1, 10)).to(device)
test_logits_s = model(x_test_small.to(device))
print(f"\n模型输出测试:")
print(f"小输入形状: {x_test_small.shape}")
print(f"输出形状: {test_logits_s.shape}")


# ==========================================
# 5. 训练循环：让模型开始学习
# ==========================================

# --- 5.1 定义损失函数和优化器 ---

# 交叉熵损失函数
# reduction='mean' 表示返回所有位置损失的平均值
criterion = nn.CrossEntropyLoss()

# Adam 优化器
# lr=1e-3 是非常稳健的学习率
# 对于小模型过拟合，我们不需要太小的学习率
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# --- 5.2 计算准确率的辅助函数 ---
def calculate_accuracy(logits, targets):
    """
    计算预测准确率
    Args:
        logits: 模型输出 [B, S, V]
        targets: 真实标签 [B, S]
    Returns:
        accuracy: 准确率 (0-1 之间)
    """
    # 在最后一维（词表维度）上找最大值的索引
    # predictions: [B, S]
    predictions = torch.argmax(logits, dim=-1)
    
    # 计算预测正确的数量
    correct = (predictions == targets).float().sum()
    
    # 计算总数量
    total = targets.numel()  # numel() 返回张量中元素的总数
    
    return (correct / total).item()


# --- 5.3 训练函数 ---
def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch):
    """
    训练一个完整的 epoch
    """
    model.train()  # 设置为训练模式（虽然我们没用 Dropout/BatchNorm，但这是好习惯）
    
    total_loss = 0
    total_acc = 0
    batch_count = 0
    
    # 遍历数据加载器中的每个 batch
    # tqdm 会显示进度条，方便观察训练进度
    # 如果没有安装 tqdm，可以去掉，直接用 for batch_idx, (x, y) in enumerate(dataloader):
    try:
        from tqdm import tqdm
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Epoch {epoch}')
    except ImportError:
        print(f"提示: 安装 tqdm 可以显示进度条 pbar = enumerate(dataloader)")
    
    for batch_idx, (x, y) in enumerate(dataloader):
        # 1. 将数据移到 GPU/CPU
        x = x.to(device)  # [B, S]
        y = y.to(device)  # [B, S]
        
        # 2. 清空梯度（非常重要！）
        # PyTorch 默认会累积梯度，每次更新前必须清零
        optimizer.zero_grad()
    
        # 3. 前向传播
        # logits: [B, S, Vocab_Size]
        logits = model(x)

        # 4. 计算损失
        # CrossEntropyLoss 要求输入形状为 [N, C]，标签形状为 [N]
        # 我们需要把 [B, S, V] 变形为 [B*S, V]
        # 把 [B, S] 变形为 [B*S]
        # view() 或 reshape() 都可以
        loss = criterion(
            logits.view(-1, logits.size(-1)),  # [B*S, V]
            y.view(-1)                          # [B*S]
        )

        # 5. 反向传播（计算梯度）
        loss.backward()

        # 6. 梯度裁剪（防止梯度爆炸）
        # 将梯度范数限制在 1.0 以内
        # 这是 Transformer 训练的标准操作
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 7. 更新参数
        optimizer.step()

        # 8. 统计指标
        total_loss += loss.item()
        total_acc += calculate_accuracy(logits, y)
        batch_count += 1

        # 9. 打印批次日志（每 50 个 batch 打印一次）
        if batch_idx % 500 == 0:
            print(f'  Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f} | Acc: {total_acc/batch_count:.4f}')
        
        # 计算平均指标
        avg_loss = total_loss / batch_count
        avg_acc = total_acc / batch_count
        
    return avg_loss, avg_acc

# --- 5.4 主训练循环 ---
print("\n" + "="*50)
print("开始训练！")
print("="*50)

# 训练轮数
# 对于几十万字的小数据集，通常需要 50-200 个 epoch 才能过拟合
# 先设置一个较大的值，观察 Loss 下降情况
NUM_EPOCHS = 100

# 记录最佳损失（用于保存最佳模型）
best_loss = float('inf')

# 训练循环
for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n{'='*50}")
    print(f"Epoch {epoch}/{NUM_EPOCHS}")
    print(f"{'='*50}")
    
    # 训练一个 epoch
    avg_loss, avg_acc = train_one_epoch(model, dataloader, optimizer, criterion, device, epoch)
    
    # 打印 epoch 统计信息
    print(f'\nEpoch {epoch} 总结:')
    print(f'  平均 Loss: {avg_loss:.4f}')
    print(f'  平均 Acc:  {avg_acc:.4f} ({avg_acc*100:.2f}%)')

    # --- 保存模型 ---
    # 如果当前 loss 是最佳的，保存模型
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'vocab_size': dataset.vocab_size,
            'embed_dim': EMBEDDING_DIM,
            'seq_len': SEQ_LEN,
            'char2idx': dataset.char2idx,
            'idx2char': dataset.idx2char,
        }, 'best_model.pth')
        print(f'  ✓ 最佳模型已保存! (Loss: {best_loss:.4f})')
    
    # --- 早停判断（过拟合判定）---
    # 如果 loss 已经非常低，说明模型已经过拟合，可以提前停止
    if avg_loss < 0.1:
        print(f'\n🎉 恭喜！Loss 已降至 {avg_loss:.4f}，模型已成功过拟合！')
        print('可以停止训练了。')
        # 如果你想继续训练，可以注释掉 break
        break
    
    # --- 定期保存检查点 ---
    if epoch % 50 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, f'checkpoint_epoch_{epoch}.pth')
        print(f'  ✓ 检查点已保存: checkpoint_epoch_{epoch}.pth')

print("\n训练完成！")


def generate_text(model, start_text, char2idx, idx2char, seq_len, device, max_new_tokens=50, temperature=0.8):
    """
    文本生成函数
    Args:
        model: 训练好的模型
        start_text: 起始文本（字符串）
        char2idx: 字符转索引字典
        idx2char: 索引转字符字典
        seq_len: 模型支持的最大序列长度
        device: 设备
        max_new_tokens: 最多生成多少个新字
        temperature: 温度系数，控制随机性
    Returns:
        生成的完整文本
    """
    model.eval()  # 切换到评估模式

    # 1. 将起始文本转为索引
    input_ids = [char2idx.get(ch, 0) for ch in start_text] # 如果字不在词表里，用 0 (UNK) 代替
    
    # 转为 Tensor 并添加 Batch 维度: [S] -> [1, S]
    input_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    generated_text = start_text

    print(f"输入开头: {start_text}")
    print("-" * 30)

    # 使用 with torch.no_grad() 关闭梯度计算，节省显存，加快速度
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 2. 截断输入，防止超过模型最大长度
            # 如果输入长度超过 seq_len，只取最后 seq_len 个字
            # 这就像一个滑动窗口，模型永远只看最后 seq_len 个字
            if input_tensor.size(1) > seq_len:
                input_tensor = input_tensor[:, -seq_len:]
            
            # 3. 前向传播
            # logits 形状: [1, Current_Seq_Len, Vocab_Size]
            logits = model(input_tensor)

            # 4. 只取最后一个时间步的预测
            # last_token_logits 形状: [1, Vocab_Size]
            last_token_logits = logits[:, -1, :]

            # 5. 应用 Temperature（温度缩放）
            # 除以 temperature 会让概率分布更尖锐或更平滑
            last_token_logits = last_token_logits / temperature

            # 6. 转换为概率分布
            probs = torch.softmax(last_token_logits, dim=-1)

            # 7. 采样
            # 我们不直接取 argmax (概率最大的那个)，而是根据概率分布随机采样
            # 这样生成的文本更多样化，不会死板
            # multinomial 返回的是索引
            next_token_idx = torch.multinomial(probs, num_samples=1)

            # 8. 拼接新字
            # 把预测出来的字加到输入末尾，准备下一轮
            input_tensor = torch.cat([input_tensor, next_token_idx], dim=1)

            # 9. 转为文字并打印
            next_char = idx2char[next_token_idx.item()]
            generated_text += next_char

            # 实时打印（可选）
            # print(next_char, end='', flush=True)
            
    return generated_text

def test():
    # --- 开始生成测试 ---

    # 1. 加载最佳模型（如果重新运行了代码，model 变量已经在内存中是最好的了）
    # 如果是重新启动脚本，需要加载 checkpoint
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    print("\n" + "="*50)
    print("开始生成文本！")
    print("="*50)


    # 2. 设置一个开头
    # 这里你可以改成你数据集中的任意一句话的开头
    prompt = "现在，我们是" 


    # 3. 生成
    # temperature 建议 0.8 左右
    # 如果想让它更“精确”复述原文，设为 0.1
    # 如果想让它更“疯狂”创作，设为 1.2
    result = generate_text(
        model=model,
        start_text=prompt,
        char2idx=dataset.char2idx,
        idx2char=dataset.idx2char,
        seq_len=SEQ_LEN,
        device=device,
        max_new_tokens=100,
        temperature=0.8
    )

    print(f"\n生成结果: {result}")
    print("="*50)

test()
