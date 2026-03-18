import torch
import torch.nn as nn

# 假设词表大小 10，嵌入维度 4
vocab_size = 10
embed_dim = 32

# --- 方法一：使用官方 nn.Embedding ---
official_emb = nn.Embedding(vocab_size, embed_dim)

# --- 方法二：纯手写实现 ---
class MyEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        # 1. 创建一个形状为 [num_embeddings, embedding_dim] 的随机矩阵
        # nn.Parameter 会把这个矩阵标记为“模型参数”，优化器会更新它
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        # 2. 根据输入的索引 x，直接去 weight 里取对应的行
        # 这里的 F.embedding 其实就是底层索引操作，等价于 self.weight[x]
        return self.weight[x]

my_emb = MyEmbedding(vocab_size, embed_dim)

# --- 测试对比 ---
# 手动将手写层的权重强行设为官方层的权重，以便对比结果
my_emb.weight.data = official_emb.weight.data.clone()

# 输入索引，比如我们要查第 0 个字和第 5 个字
input_idx = torch.tensor([0, 5])

res_official = official_emb(input_idx)
res_my = my_emb(input_idx)

print("官方 Embedding 结果:\n", res_official)
print("手写 Embedding 结果:\n", res_my)
print("两者是否一致:", torch.allclose(res_official, res_my))