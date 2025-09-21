from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# 配置日志记录器，用于跟踪模型训练和调试信息
logger = logging.getLogger(__name__)


class BasicsTransformerLM(nn.Module):
    """基础Transformer语言模型
    
    这是一个用于语言建模任务的标准Transformer架构实现。
    该模型基于"Attention Is All You Need"论文中的架构设计。

    参数:
        vocab_size: int
            词汇表大小，即模型需要预测的不同词汇项目数量
        context_length: int
            上下文长度，即模型一次能处理的最大token数量
        d_model: int
            模型嵌入和子层输出的维度大小
        num_layers: int
            Transformer层的数量，决定模型的深度
        num_heads: int
            多头注意力机制中的头数。d_model必须能被num_heads整除
        d_ff: int
            前馈神经网络内层的维度大小（论文3.3节）
        attn_pdrop: Optional[float], 默认为None
            如果给定，以此概率对注意力概率进行dropout
        residual_pdrop: Optional[float], 默认为None
            如果给定，在每个子层的输出添加到子层输入并归一化之前应用dropout（论文5.4节）

    返回:
        形状为`(batch_size, sequence_length, d_model)`的FloatTensor
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
    ):
        # 存储模型配置，用于序列化和反序列化
        # 保存所有初始化参数，除了self和特殊方法参数
        self.config = {
            k: v
            for k, v in locals().items()
            if k != "self" and not (k.startswith("__") and k.endswith("__"))
        }
        super().__init__()
        self.context_length = context_length  # 保存上下文长度
        self.d_model = d_model  # 保存模型维度
        
        # 词汇嵌入层：将token ID转换为d_model维度的向量
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        
        # 位置嵌入层：为每个位置学习位置编码
        self.position_embeddings = nn.Embedding(context_length, d_model)
        
        # 创建多个Transformer层的堆叠
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    attn_pdrop=attn_pdrop,
                    residual_pdrop=residual_pdrop,
                )
                for _ in range(num_layers)  # 创建num_layers个相同的层
            ]
        )
        
        # 最终的层归一化，用于稳定训练
        self.ln_final = nn.LayerNorm(d_model, bias=False)
        
        # 语言建模头：将隐藏状态映射到词汇表概率分布
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 保存残差dropout概率
        self.residual_pdrop = residual_pdrop
        # 报告模型参数数量（以百万为单位）
        logger.info(
            "非嵌入参数数量: %.2fM" % (self.get_num_params() / 1e6,)
        )

    def get_num_params(self, non_embedding=True):
        """
        返回模型中的参数数量
        
        参数:
            non_embedding: bool, 默认为True
                如果为True，则从总参数数中减去token和位置嵌入的参数数量
                这样可以更好地比较不同词汇表大小模型的实际计算复杂度
        
        返回:
            int: 模型参数总数
        """
        # 计算所有参数的总数量
        n_params = sum(p.numel() for p in self.parameters())
        
        if non_embedding:
            # 减去嵌入层参数，因为它们通常与词汇表大小相关，
            # 而不是模型的核心计算能力
            n_params -= self.position_embeddings.weight.numel()  # 减去位置嵌入参数
            n_params -= self.token_embeddings.weight.numel()     # 减去词汇嵌入参数
        
        return n_params

    def forward(self, x: torch.LongTensor):
        """
        前向传播方法，计算模型输出
        
        参数:
            x: torch.LongTensor, 形状为`(batch_size, sequence_length)`
                输入的token ID序列，用于语言建模

        返回:
            torch.FloatTensor, 形状为(batch_size, sequence_length, vocab_size)
                每个token对应的下一个词的概率分布预测
        """
        # 获取输入序列的长度
        _, sequence_length = x.size()
        
        # 将token ID转换为嵌入向量
        # 形状: (batch_size, sequence_length, d_model)
        # 注意：原始论文提到在嵌入层中将权重乘以sqrt(d_model)，
        # 但这里我们没有这样做
        embedded_tokens = self.token_embeddings(x)

        # 生成位置索引序列 [0, 1, 2, ..., sequence_length-1]
        # 形状: (1, sequence_length)
        positions = torch.arange(
            0, sequence_length, dtype=torch.long, device=x.device
        ).unsqueeze(0)
        
        # 将位置索引转换为位置嵌入向量
        # 形状: (1, sequence_length, d_model)
        embedded_positions = self.position_embeddings(positions)
        
        # 将词汇嵌入和位置嵌入相加，得到最终的输入表示
        # 形状: (batch_size, sequence_length, d_model)
        x = embedded_tokens + embedded_positions
        # 如果设置了dropout，在输入上应用dropout正则化
        if self.residual_pdrop:
            # 形状: (batch_size, sequence_length, d_model)
            x = F.dropout(x, self.residual_pdrop)
            
        # 依次通过所有Transformer层
        for layer in self.layers:
            # 每个层都保持相同的形状: (batch_size, sequence_length, d_model)
            x = layer(x)
            
        # 最终的层归一化，稳定输出
        # 形状: (batch_size, sequence_length, d_model)
        x = self.ln_final(x)
        
        # 将隐藏状态映射到词汇表上，得到每个位置的词汇概率分布
        # 形状: (batch_size, sequence_length, vocab_size)
        logits = self.lm_head(x)
        
        return logits

    @torch.no_grad()
    def generate(
        self,
        x: torch.LongTensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ):
        """
        文本生成方法，使用自回归方式生成新的token
        使用@torch.no_grad()装饰器禁用梯度计算，提高推理效率
        
        参数:
            x: torch.LongTensor, 形状为`(1, sequence_length)`或`(sequence_length,)`
                用于条件生成的输入token ID序列
            max_new_tokens: int
                最大生成token数量
            temperature: float, 默认为1.0
                生成时使用的温度参数，控制随机性（越小越确定性）
            top_k: Optional[int], 默认为None
                如果提供，只从概率最高的`top_k`个词汇中采样
            eos_token_id: Optional[int], 默认为None
                如果提供，生成到该ID时停止生成

        返回:
            torch.LongTensor, 形状为(max_new_tokens,)
                生成的新token序列
        """
        # 如果输入是1维的，添加batch维度
        if x.dim() == 1:
            x = x.unsqueeze(0)
            
        # 记录原始序列长度，用于最后提取新生成的token
        original_sequence_length = x.size(-1)
        
        # 迭代生成每个新token
        for _ in range(max_new_tokens):
            # 如果输入超过模型的上下文长度，只保留最后`context_length`个token
            # 这符合滑动窗口的做法
            x = x[:, -self.context_length :] if x.size(1) > self.context_length else x
            
            # 通过模型前向传播获取logits
            logits = self.forward(x)
            
            # 取最后一个位置的logits，用于预测下一个token
            next_token_logits = logits[:, -1]
            # 应用温度缩放，控制输出的随机性
            # 温度越低，输出越确定性；温度越高，输出越随机
            temperature_scaled_next_token_logits = next_token_logits / temperature
            
            # 如果设置了top-k采样，只从分数最高的k个token中选择
            if top_k:
                # 获取top-k个最高分数的token
                topk_values, _ = torch.topk(
                    temperature_scaled_next_token_logits,
                    min(top_k, temperature_scaled_next_token_logits.size(-1)),
                )
                
                # 获取第k个元素的分数作为阈值，低于该阈值的项将被遮罩
                threshold = topk_values[:, -1]
                topk_mask = temperature_scaled_next_token_logits < threshold
                
                # 将低于阈值的logits设置为负无穷，使其概率接近于0
                temperature_scaled_next_token_logits.masked_fill(
                    topk_mask, float("-inf")
                )
            # 将logits转换为概率分布
            next_token_probabilities = F.softmax(
                temperature_scaled_next_token_logits, dim=-1
            )
            
            # 从概率分布中采样下一个token
            next_token_id = torch.multinomial(next_token_probabilities, 1)
            
            # 如果生成了结束标记token，则停止生成
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
                
            # 将新生成的token添加到序列末尾
            x = torch.cat((x, next_token_id), dim=-1)
            
        # 提取新生成的token（去除原始输入部分）
        new_token_ids = x[:, original_sequence_length:]
        return new_token_ids

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str):
        """
        从预训练模型文件加载模型
        
        参数:
            pretrained_model_path: str
                预训练模型文件夹路径，应包含model_config.json和model.pt文件
        
        返回:
            BasicsTransformerLM: 加载完成的模型实例
        """
        # 加载模型配置文件
        config_path = os.path.join(pretrained_model_path, "model_config.json")
        with open(config_path) as f:
            config = json.load(f)
            
        # 根据配置创建模型实例
        model = cls(**config)
        
        # 加载模型权重文件
        weights_path = os.path.join(pretrained_model_path, "model.pt")
        state_dict = torch.load(weights_path)

        # 移除编译模型序列化时带来的"_orig_mod."前缀
        unwanted_prefix = "_orig_mod."
        for k, _ in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                # 重命名参数键，去除不需要的前缀
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
                
        # 加载模型权重
        model.load_state_dict(state_dict)
        return model


class TransformerBlock(nn.Module):
    """单个Transformer层

    这实现了Transformer的单个层，如论文3.1节所述。
    每个层包含多头注意力机制和前馈神经网络两个子层。

    参数:
        d_model: int
            模型嵌入和子层输出的维度大小
        num_heads: int
            多头注意力机制中的头数。d_model必须能被num_heads整除
        d_ff: int
            前馈神经网络内层的维度大小（论文3.3节）
        attn_pdrop: Optional[float], 默认为None
            如果给定，以此概率对注意力概率进行dropout
        residual_pdrop: Optional[float], 默认为None
            如果给定，在每个子层的输出添加到子层输入并归一化之前应用dropout（论文5.4节）

    返回:
        形状为`(batch_size, sequence_length, d_model)`的FloatTensor
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
    ):
        super().__init__()
        
        # 多头注意力机制，使用PyTorch的内置实现
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,           # 嵌入维度
            num_heads=num_heads,         # 注意力头数
            dropout=attn_pdrop if attn_pdrop else 0.0,  # 注意力概率dropout
            bias=False,                  # 不使用偏置
            add_bias_kv=False,          # 不在key和value中添加偏置
            add_zero_attn=False,        # 不添加零注意力
            kdim=None,                  # key维度（默认与d_model相同）
            vdim=None,                  # value维度（默认与d_model相同）
            batch_first=True,           # batch维度在第一位
        )
        
        # 第一个层归一化（在注意力之前）
        self.ln1 = nn.LayerNorm(d_model, bias=False)
        
        # 前馈神经网络子层
        self.ffn = FFN(d_model=d_model, d_ff=d_ff)
        
        # 第二个层归一化（在前馈神经网络之前）
        self.ln2 = nn.LayerNorm(d_model, bias=False)
        
        # 保存残差dropout概率
        self.residual_pdrop = residual_pdrop

    def forward(self, x: torch.FloatTensor):
        """
        Transformer块的前向传播方法
        
        参数:
            x: torch.FloatTensor, 形状为`(batch_size, sequence_length, d_model)`
                需要用Transformer块处理的输入

        返回:
            torch.FloatTensor, 形状为`(batch_size, sequence_length, d_model)`
                处理后的输出
        """
        # 注意：这是一个pre-norm Transformer，与原始论文中的描述不同
        # 在pre-norm中，层归一化在注意力和前馈网络之前应用
        
        # 应用多头自注意力子层
        x_ln = self.ln1(x)  # 先进行层归一化
        
        # 生成因果遮罩，确保模型只能看到当前位置之前的token
        causal_mask = nn.Transformer.generate_square_subsequent_mask(x.size(1))
        
        # 执行自注意力计算（query, key, value都来自同一个输入）
        x_attn = self.attn(
            x_ln, x_ln, x_ln,           # query, key, value都是x_ln
            need_weights=False,         # 不需要返回注意力权重
            attn_mask=causal_mask,      # 使用因果遮罩
            is_causal=True              # 明确指定这是因果注意力
        )[0]  # 只取第一个返回值（注意力输出）
        
        # 如果设置了dropout，对注意力输出应用dropout
        if self.residual_pdrop is not None:
            x_attn = F.dropout(x_attn, self.residual_pdrop)
            
        # 残差连接：将注意力输出与原始输入相加
        attn_sublayer_output = x + x_attn

        # 应用前馈神经网络子层
        x_ffn = self.ffn(self.ln2(attn_sublayer_output))  # 先层归一化，再进入FFN
        
        # 如果设置了dropout，对FFN输出应用dropout
        if self.residual_pdrop is not None:
            x_ffn = F.dropout(x_ffn, self.residual_pdrop)
            
        # 残差连接：将FFN输出与注意力子层输出相加
        ffn_sublayer_output = attn_sublayer_output + x_ffn
        
        return ffn_sublayer_output


class FFN(nn.Module):
    """
    前馈神经网络（Feed-Forward Network）
    
    实现Transformer中的位置全连接前馈网络。
    结构：线性层 -> GELU激活 -> 线性层
    """
    
    def __init__(self, d_model: int, d_ff: int):
        """
        参数:
            d_model: int
                输入和输出的维度
            d_ff: int
                隐藏层的维度（通常是d_model的4倍）
        """
        super().__init__()
        # 第一个线性层：将输入从 d_model 扩展到 d_ff
        self.w1 = nn.Linear(d_model, d_ff)
        # 第二个线性层：将维度从 d_ff 压缩回 d_model
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        """
        前向传播方法
        
        参数:
            x: torch.Tensor
                输入张量，形状为(..., d_model)
        
        返回:
            torch.Tensor
                输出张量，形状与输入相同
        """
        # 第一个线性变换：扩展维度
        x = self.w1(x)
        # GELU激活函数（Gaussian Error Linear Unit）
        # 相比ReLU，GELU更平滑，在Transformer中表现更好
        x = F.gelu(x)
        # 第二个线性变换：恢复原始维度
        x = self.w2(x)
        return x
