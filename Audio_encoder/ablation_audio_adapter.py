"""
可消融的AudioAdapter
用于Audio模块内部的消融实验
"""

import torch
import torch.nn as nn


class AblationAudioAdapter(nn.Module):
    """
    可消融的AudioAdapter

    通过配置控制是否使用各个组件，用于消融实验
    """

    def __init__(
        self,
        original_adapter,
        use_l2_norm=True,
        use_layer_norm=True,
        use_attention=True,
        use_residual=True,
        shuffle_audio=False
    ):
        """
        Args:
            original_adapter: 原始的AudioAdapter（已训练权重）
            use_l2_norm: 是否使用L2归一化
            use_layer_norm: 是否使用LayerNorm
            use_attention: 是否使用自注意力
            use_residual: 是否使用残差连接
            shuffle_audio: 是否打乱batch内的音频特征（用于消融实验）
        """
        super().__init__()

        # 复制原始权重
        self.audio_projection = original_adapter.audio_projection
        self.num_audio_tokens = original_adapter.num_audio_tokens
        self.hidden_dim = original_adapter.hidden_dim

        # 消融配置
        self.use_l2_norm = use_l2_norm
        self.use_layer_norm = use_layer_norm
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.shuffle_audio = shuffle_audio

        # 复制注意力相关组件（如果需要）
        if self.use_attention and hasattr(original_adapter, 'attention'):
            self.attention = original_adapter.attention

        # 复制LayerNorm（如果需要，无论是否使用attention）
        if self.use_layer_norm and hasattr(original_adapter, 'norm'):
            self.norm = original_adapter.norm

    def forward(self, audio_features):
        """
        前向传播

        Args:
            audio_features: 音频特征 [batch_size, audio_dim]

        Returns:
            audio_tokens: 音频token [batch_size, num_audio_tokens, hidden_dim]
        """
        batch_size = audio_features.size(0)

        # 0. 可选：打乱音频（用于消融实验）
        if self.shuffle_audio and batch_size > 1:
            # 生成打乱索引
            shuffle_indices = torch.randperm(batch_size, device=audio_features.device)
            audio_features = audio_features[shuffle_indices]

        # ① 可选：L2归一化
        if self.use_l2_norm:
            audio_norm = torch.norm(audio_features, p=2, dim=1, keepdim=True)
            audio_features = audio_features / (audio_norm + 1e-8)

        # ② 线性投影（必需）
        audio_tokens = self.audio_projection(audio_features)
        audio_tokens = audio_tokens.view(batch_size, self.num_audio_tokens, self.hidden_dim)

        # ③ 可选：LayerNorm（可以在attention之外独立使用）
        if self.use_layer_norm:
            audio_tokens = self.norm(audio_tokens)

        # ④+⑤ 可选：注意力机制
        if self.use_attention:
            # 自注意力
            attn_output, _ = self.attention(
                audio_tokens,
                audio_tokens,
                audio_tokens
            )

            # 残差连接
            if self.use_residual:
                audio_tokens = audio_tokens + attn_output
            else:
                audio_tokens = attn_output

        return audio_tokens

    @classmethod
    def from_pretrained(cls, original_adapter, ablation_config):
        """
        从原始AudioAdapter创建消融版本

        Args:
            original_adapter: 原始的AudioAdapter
            ablation_config: 消融配置字符串
                - 'full': 完整模型
                - 'no_attention': 去掉自注意力
                - 'minimal': 最简版本（L2+线性投影）

        Returns:
            AblationAudioAdapter实例
        """
        # 预定义的消融配置
        # 消融链：full → no_residual → no_layer_norm → no_attention → minimal
        configs = {
            'full': {
                'use_l2_norm': True,
                'use_layer_norm': True,
                'use_attention': True,
                'use_residual': True,
                'shuffle_audio': False
            },
            'shuffled_audio': {
                'use_l2_norm': True,
                'use_layer_norm': True,
                'use_attention': True,
                'use_residual': True,
                'shuffle_audio': True
            },
            'no_residual': {
                # L2 + Linear + LayerNorm + Attention
                'use_l2_norm': True,
                'use_layer_norm': True,
                'use_attention': True,
                'use_residual': False,
                'shuffle_audio': False
            },
            'no_layer_norm': {
                # L2 + Linear + Attention
                'use_l2_norm': True,
                'use_layer_norm': False,
                'use_attention': True,
                'use_residual': False,
                'shuffle_audio': False
            },
            'no_attention': {
                # L2 + Linear
                'use_l2_norm': True,
                'use_layer_norm': False,
                'use_attention': False,
                'use_residual': False,
                'shuffle_audio': False
            },
            'minimal': {
                # 同 no_attention，仅L2 + Linear（保留为了兼容性）
                'use_l2_norm': True,
                'use_layer_norm': False,
                'use_attention': False,
                'use_residual': False,
                'shuffle_audio': False
            },
            # 以下配置保留用于兼容或特殊用途
            'no_l2_norm': {
                'use_l2_norm': False,
                'use_layer_norm': True,
                'use_attention': True,
                'use_residual': True,
                'shuffle_audio': False
            }
        }

        if ablation_config not in configs:
            raise ValueError(f"Unknown ablation config: {ablation_config}. "
                           f"Available: {list(configs.keys())}")

        config = configs[ablation_config]
        return cls(original_adapter, **config)


def replace_audio_adapter(model, ablation_config):
    """
    替换模型中的AudioAdapter为消融版本

    Args:
        model: 原始的MASC模型
        ablation_config: 消融配置 ('no_attention', 'minimal', etc.)

    Returns:
        修改后的模型
    """
    # 替换AudioAdapter
    if hasattr(model, 'audio_adapter') and model.audio_adapter is not None:
        original_adapter = model.audio_adapter
        ablation_adapter = AblationAudioAdapter.from_pretrained(
            original_adapter,
            ablation_config
        )
        model.audio_adapter = ablation_adapter
        print(f"✓ Replaced AudioAdapter with ablation version: {ablation_config}")
        # 打印配置确认
        print(f"  - use_l2_norm: {ablation_adapter.use_l2_norm}")
        print(f"  - use_layer_norm: {ablation_adapter.use_layer_norm}")
        print(f"  - use_attention: {ablation_adapter.use_attention}")
        print(f"  - use_residual: {ablation_adapter.use_residual}")
        print(f"  - shuffle_audio: {ablation_adapter.shuffle_audio}")
    else:
        print(f"✗ Model does not have audio_adapter attribute")

    return model
