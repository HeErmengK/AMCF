"""
HuBERT音频编码器模块
加载预训练的HuBERT模型并提取音频特征
"""

import torch
import torch.nn as nn
from transformers import HubertModel, HubertConfig
from typing import Optional


class HuBERTEncoder(nn.Module):
    """
    HuBERT音频编码器
    使用预训练的HuBERT模型提取音频特征
    """

    def __init__(
        self,
        model_name='facebook/hubert-large',
        freeze_layers=True,
        use_projection=True,
        projection_dim=768
    ):
        """
        Args:
            model_name: HuBERT模型名称
            freeze_layers: 是否冻结预训练层
            use_projection: 是否使用投影层将特征映射到目标维度
            projection_dim: 投影层输出维度
        """
        super().__init__()

        # 加载预训练HuBERT模型
        print(f"Loading HuBERT model: {model_name}")
        self.hubert = HubertModel.from_pretrained(model_name)
        self.hidden_size = self.hubert.config.hidden_size
        print(f"HuBERT hidden size: {self.hidden_size}")

        # 冻结预训练层
        if freeze_layers:
            print("Freezing HuBERT layers")
            for param in self.hubert.parameters():
                param.requires_grad = False

        # 投影层：将HuBERT特征映射到目标维度
        self.use_projection = use_projection
        if use_projection:
            self.projection = nn.Linear(self.hidden_size, projection_dim)
            self.output_dim = projection_dim
        else:
            self.output_dim = self.hidden_size

    def forward(
        self,
        audio_features,
        attention_mask=None,
        return_dict=True
    ):
        """
        前向传播

        Args:
            audio_features: 音频特征 [batch_size, sequence_length, hidden_size]
                           或者原始音频波形 [batch_size, audio_samples]
            attention_mask: 注意力掩码
            return_dict: 是否返回字典格式

        Returns:
            如果输入是预提取的特征: 直接返回投影后的特征
            如果输入是原始音频: 通过HuBERT提取特征后返回
        """
        # 如果输入是预提取的特征（维度较小），直接返回
        if audio_features.shape[-1] == self.output_dim:
            # 已经是目标维度，直接返回
            if return_dict:
                return {
                    'last_hidden_state': audio_features,
                    'audio_embeds': audio_features.mean(dim=1)  # 池化
                }
            return audio_features

        # 如果输入是原始音频特征（HuBERT维度），进行投影
        if self.use_projection:
            audio_features = self.projection(audio_features)

        if return_dict:
            return {
                'last_hidden_state': audio_features,
                'audio_embeds': audio_features.mean(dim=1)  # 池化
            }

        return audio_features

    def extract_features(self, audio_values, attention_mask=None):
        """
        从原始音频波形提取特征

        Args:
            audio_values: 原始音频波形 [batch_size, audio_samples]
            attention_mask: 注意力掩码

        Returns:
            features: 提取的音频特征 [batch_size, sequence_length, hidden_size]
        """
        outputs = self.hubert(
            audio_values,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        # 使用最后一层隐藏状态
        features = outputs.last_hidden_state

        # 如果需要投影
        if self.use_projection:
            features = self.projection(features)

        return features


class HuBERTFeatureExtractor(nn.Module):
    """
    HuBERT特征提取器
    用于从原始音频提取特征，可以集成到模型中进行端到端训练
    """

    def __init__(
        self,
        model_name='facebook/hubert-large',
        freeze_encoder=True,
        output_dim=768
    ):
        """
        Args:
            model_name: HuBERT模型名称
            freeze_encoder: 是否冻结编码器
            output_dim: 输出特征维度
        """
        super().__init__()

        self.hubert = HubertModel.from_pretrained(model_name)
        self.hidden_size = self.hubert.config.hidden_size

        if freeze_encoder:
            for param in self.hubert.parameters():
                param.requires_grad = False

        # 投影层
        self.projection = nn.Linear(self.hidden_size, output_dim)
        self.output_dim = output_dim

    def forward(self, audio_values, attention_mask=None):
        """
        前向传播

        Args:
            audio_values: 原始音频波形 [batch_size, audio_samples]
            attention_mask: 注意力掩码

        Returns:
            audio_features: 音频特征 [batch_size, output_dim]
        """
        # 提取HuBERT特征
        with torch.set_grad_enabled(not self.hubert.encoder.layers[0].requires_grad):
            outputs = self.hubert(
                audio_values,
                attention_mask=attention_mask
            )

        # 使用最后一层隐藏状态的第一个token（类似[CLS]）
        # 或者平均池化
        features = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
        features = features.mean(dim=1)  # [batch, hidden_size] 平均池化

        # 投影到目标维度
        audio_features = self.projection(features)  # [batch, output_dim]

        return audio_features


def from_pretrained(model_path, model_name='facebook/hubert-large', **kwargs):
    """
    加载预训练的HuBERT编码器

    Args:
        model_path: 模型路径（用于兼容性）
        model_name: HuBERT模型名称
        **kwargs: 其他参数

    Returns:
        model: HuBERT编码器
    """
    model = HuBERTEncoder(model_name=model_name, **kwargs)
    return model
