"""
Day05 - 深度学习：Transformer从零实现

重点：Attention Is All You Need 论文公式 → PyTorch代码的翻译
不解释概念，只讲代码怎么写、为什么这样写

核心公式对照：
1. Attention(Q,K,V) = softmax(QK^T / √d_k) V
2. MultiHead: head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
   → Concat(head_1,...,head_h) W^O
3. FFN(x) = max(0, xW_1+b_1)W_2+b_2
4. LayerNorm: (x - μ) / √(σ² + ε)
5. Positional Encoding: PE(pos,2i) = sin(pos/10000^(2i/d))
                         PE(pos,2i+1) = cos(pos/10000^(2i/d))
"""

import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("dl_day05")


# ============================================================
# 1. Scaled Dot-Product Attention
# ============================================================

class ScaledDotProductAttention(nn.Module):
    """Attention(Q,K,V) = softmax(QK^T / √d_k) V

    代码翻译：
    - QK^T → torch.matmul(Q, K.transpose(-2,-1))
    - /√d_k → 除以 math.sqrt(d_k)
    - softmax → F.softmax(..., dim=-1)
    - 乘V → torch.matmul(attn_weights, V)

    维度变化（假设batch=32, seq_len=10, d_k=64）：
    Q: (32, 10, 64)
    K: (32, 10, 64) → transpose → (32, 64, 10)
    QK^T: (32, 10, 64) @ (32, 64, 10) = (32, 10, 10)  ← 注意力矩阵
    softmax: (32, 10, 10) → 每行和为1
    乘V: (32, 10, 10) @ (32, 10, 64) = (32, 10, 64)
    """
    def __init__(self, d_k: int, dropout: float = 0.1):
        super().__init__()
        self.scale = math.sqrt(d_k)  # √d_k
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        # QK^T / √d_k
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # mask：把不该看的位置设为-inf，softmax后变成0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # softmax → 注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 乘V
        return torch.matmul(attn_weights, V), attn_weights


# ============================================================
# 2. Multi-Head Attention
# ============================================================

class MultiHeadAttention(nn.Module):
    """多头注意力：h个头并行计算，然后拼接

    代码实现方式：
    - 不用h个独立的Linear层
    - 用一个大的Linear(d_model, h*d_k)一次性投影
    - 再view成(batch, seq_len, h, d_k) → transpose成(batch, h, seq_len, d_k)
    - 这样一次matmul就计算了所有头

    为什么这样写？效率！一次矩阵乘法比h次快得多
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度

        # Q/K/V投影：d_model → d_model（= h * d_k）
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # 输出投影：h*d_k → d_model
        self.W_O = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.d_k, dropout)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # 1. 线性投影 + 拆分多头
        # (batch, seq_len, d_model) → (batch, seq_len, h, d_k) → (batch, h, seq_len, d_k)
        q = self.W_Q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 2. Scaled Dot-Product Attention
        # mask扩展到多头维度：(batch, 1, seq_len, seq_len)
        if mask is not None:
            mask = mask.unsqueeze(1)

        attn_output, attn_weights = self.attention(q, k, v, mask)

        # 3. 拼接多头
        # (batch, h, seq_len, d_k) → (batch, seq_len, h, d_k) → (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 4. 输出投影
        output = self.W_O(attn_output)

        return output, attn_weights


# ============================================================
# 3. Position-wise Feed-Forward Network
# ============================================================

class PositionWiseFFN(nn.Module):
    """FFN(x) = max(0, xW_1+b_1)W_2+b_2

    代码：两层Linear + ReLU
    中间维度d_ff通常是d_model的4倍（如512→2048→512）

    为什么中间要扩展4倍？
    → 增加非线性表达能力，类似"先升维再降维"
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.ffn(x)


# ============================================================
# 4. Layer Normalization
# ============================================================

class LayerNorm(nn.Module):
    """LayerNorm: (x - μ) / √(σ² + ε)

    代码直接用nn.LayerNorm，这里手写是为了展示公式

    为什么Transformer用LayerNorm不用BatchNorm？
    - BatchNorm: 沿batch维度归一化 → 序列长度不同时难处理
    - LayerNorm: 沿feature维度归一化 → 每个样本独立，不受batch影响
    - RNN/Transformer用LayerNorm，CNN用BatchNorm
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))  # 可学习缩放
        self.beta = nn.Parameter(torch.zeros(d_model))  # 可学习偏移
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


# ============================================================
# 5. Positional Encoding
# ============================================================

class PositionalEncoding(nn.Module):
    """PE(pos,2i) = sin(pos / 10000^(2i/d_model))
    PE(pos,2i+1) = cos(pos / 10000^(2i/d_model))

    代码翻译：
    1. 生成位置序列 [0,1,2,...,max_len]
    2. 生成维度序列 [0,1,2,...,d_model/2]
    3. 计算 10000^(2i/d_model) 作为分母
    4. pos / 分母 → sin/cos

    为什么用sin/cos？
    - 相对位置关系：PE(pos+k)可以表示为PE(pos)的线性函数
    - 不需要学习，泛化到任意长度
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # (max_len, d_model) 的位置编码矩阵
        pe = torch.zeros(max_len, d_model)

        # 位置：[0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # 分母：10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        # 偶数维用sin，奇数维用cos
        pe[:, 0::2] = torch.sin(position * div_term)  # (max_len, d_model/2)
        pe[:, 1::2] = torch.cos(position * div_term)  # (max_len, d_model/2)

        # 加batch维度：(1, max_len, d_model)，方便广播
        pe = pe.unsqueeze(0)

        # register_buffer：不参与梯度计算，但会随模型保存/加载
        # 不用nn.Parameter因为PE不需要学习
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        # self.pe[:, :x.size(1)] 取前seq_len个位置
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ============================================================
# 6. Encoder Layer
# ============================================================

class EncoderLayer(nn.Module):
    """一个Encoder层 = Self-Attention + FFN，各带残差连接和LayerNorm

    结构（Pre-LN，GPT风格）：
    x → LayerNorm → Self-Attention → +残差 → LayerNorm → FFN → +残差

    原论文是Post-LN（先Attention再LayerNorm），但Pre-LN训练更稳定
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-Attention + 残差 + LayerNorm
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask)
        x = x + self.dropout1(attn_out)

        # FFN + 残差 + LayerNorm
        x = x + self.dropout2(self.ffn(self.norm2(x)))

        return x


# ============================================================
# 7. Decoder Layer
# ============================================================

class DecoderLayer(nn.Module):
    """一个Decoder层 = Masked Self-Attention + Cross-Attention + FFN

    两个mask：
    - tgt_mask: 因果mask（不能看未来的token）
    - src_mask: padding mask（不看padding位置）
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        # Masked Self-Attention（只看已生成的token）
        attn_out, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), tgt_mask)
        x = x + self.dropout1(attn_out)

        # Cross-Attention（看encoder的输出）
        attn_out, _ = self.cross_attn(self.norm2(x), enc_output, enc_output, src_mask)
        x = x + self.dropout2(attn_out)

        # FFN
        x = x + self.dropout3(self.ffn(self.norm3(x)))

        return x


# ============================================================
# 8. 完整Transformer
# ============================================================

class Transformer(nn.Module):
    """完整Transformer = Embedding + PE + N×Encoder + N×Decoder + Linear

    参数量估算（d_model=512, n_heads=8, d_ff=2048, N=6）：
    - 每个Encoder层: 4×d_model² + 2×d_model×d_ff ≈ 2.4M
    - 6层Encoder: ~14.4M
    - Decoder类似: ~17.3M（多了cross-attention）
    - 总计: ~65M参数（原始论文）
    """
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        n_layers: int = 6,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()

        # Embedding：词ID → d_model维向量
        # 乘√d_model是因为PE的值较小，缩放后embedding和PE量级匹配
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)
        self.d_model = d_model

        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)

        # N层Encoder/Decoder
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])

        # 输出投影：d_model → tgt_vocab_size
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        # 权重共享：embedding和输出投影共享权重（节省参数）
        # 原论文没做，但很多后续工作做了
        # self.output_proj.weight = self.tgt_embed.weight

    @staticmethod
    def make_causal_mask(seq_len: int, device: torch.device = None) -> torch.Tensor:
        """生成因果mask：上三角为0，下三角为1

        [[1,0,0,0],
         [1,1,0,0],
         [1,1,1,0],
         [1,1,1,1]]

        作用：第i个位置只能看0~i的位置，不能看未来
        """
        return torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """Encoder前向传播"""
        # Embedding × √d_model + PE
        x = self.src_embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(self, tgt: torch.Tensor, enc_output: torch.Tensor,
               tgt_mask: torch.Tensor = None, src_mask: torch.Tensor = None) -> torch.Tensor:
        """Decoder前向传播"""
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        for layer in self.decoder_layers:
            x = layer(x, enc_output, tgt_mask, src_mask)

        return self.output_proj(x)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encode(src, src_mask)
        logits = self.decode(tgt, enc_output, tgt_mask, src_mask)
        return logits


# ============================================================
# 验证：维度检查
# ============================================================

def verify_dimensions():
    """验证Transformer各组件的维度是否正确"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 2
    src_len = 10
    tgt_len = 8
    src_vocab = 1000
    tgt_vocab = 800
    d_model = 512
    n_heads = 8

    model = Transformer(src_vocab, tgt_vocab, d_model=d_model, n_heads=n_heads, n_layers=2)
    model = model.to(device)

    # 模拟输入：batch个整数序列
    src = torch.randint(0, src_vocab, (batch_size, src_len)).to(device)
    tgt = torch.randint(0, tgt_vocab, (batch_size, tgt_len)).to(device)

    # 因果mask
    tgt_mask = Transformer.make_causal_mask(tgt_len, device)

    # 前向传播
    logits = model(src, tgt, tgt_mask=tgt_mask)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 70)
    print("  Transformer 维度验证")
    print("=" * 70)
    print(f"  输入: src={list(src.shape)}, tgt={list(tgt.shape)}")
    print(f"  输出: logits={list(logits.shape)}")
    print(f"  期望: logits=({batch_size}, {tgt_len}, {tgt_vocab})")
    print(f"  ✓ 维度正确！" if logits.shape == (batch_size, tgt_len, tgt_vocab) else "  ✗ 维度错误！")
    print(f"\n  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    # 逐步验证各组件
    print("\n" + "=" * 70)
    print("  各组件维度")
    print("=" * 70)

    # 1. Embedding + PE
    src_emb = model.src_embed(src) * math.sqrt(d_model)
    src_pe = model.pos_enc(src_emb)
    print(f"  Embedding+PE: {list(src.shape)} → {list(src_pe.shape)}")

    # 2. Multi-Head Attention
    mha = MultiHeadAttention(d_model, n_heads).to(device)
    attn_out, attn_weights = mha(src_pe, src_pe, src_pe)
    print(f"  MultiHeadAttention: {list(src_pe.shape)} → output {list(attn_out.shape)}, weights {list(attn_weights.shape)}")

    # 3. FFN
    ffn = PositionWiseFFN(d_model, 2048).to(device)
    ffn_out = ffn(attn_out)
    print(f"  FFN: {list(attn_out.shape)} → {list(ffn_out.shape)}")

    print("\n" + "=" * 70)
    print("  公式→代码对照表")
    print("=" * 70)
    print("""
  论文公式                              PyTorch代码
  ─────────────────────────────────    ─────────────────────────────────
  QK^T                                 torch.matmul(Q, K.transpose(-2,-1))
  /√d_k                                / math.sqrt(d_k)
  softmax                              F.softmax(scores, dim=-1)
  mask                                 scores.masked_fill(mask==0, -1e9)
  QW^Q                                 self.W_Q(Q)
  view+transpose拆多头                 .view(b,-1,h,d_k).transpose(1,2)
  concat多头                           .transpose(1,2).contiguous().view(b,-1,d_model)
  sin(pos/10000^(2i/d))                torch.sin(position * div_term)
  LayerNorm                            (x - mean) / (std + eps) * γ + β
  残差连接                             x = x + sublayer(x)
""")


if __name__ == "__main__":
    verify_dimensions()
