"""
音频适配器模块
将音频特征适配到可以与文本特征融合的格式
"""

import torch
import torch.nn as nn


class AudioAdapter(nn.Module):
    """
    音频适配器
    将音频特征转换为可以与文本特征拼接的格式
    """

    def __init__(
        self,
        audio_dim=768,
        hidden_dim=768,
        num_audio_tokens=1,
        use_attention=True
    ):
        """
        Args:
            audio_dim: 音频特征维度
            hidden_dim: 隐藏层维度（与文本编码器一致）
            num_audio_tokens: 音频token数量
            use_attention: 是否使用注意力机制
        """
        super().__init__()

        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim
        self.num_audio_tokens = num_audio_tokens

        # 投影层：将音频特征投影到隐藏维度
        self.audio_projection = nn.Linear(audio_dim, hidden_dim * num_audio_tokens)

        # 可选：使用注意力机制
        self.use_attention = use_attention
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=8,
                batch_first=True
            )
            self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, audio_features):
        """
        前向传播

        Args:
            audio_features: 音频特征 [batch_size, audio_dim]

        Returns:
            audio_tokens: 音频token [batch_size, num_audio_tokens, hidden_dim]
        """
        batch_size = audio_features.size(0)

        # L2归一化音频特征（稳定训练）
        audio_norm = torch.norm(audio_features, p=2, dim=1, keepdim=True)
        audio_features = audio_features / (audio_norm + 1e-8)  # 添加epsilon防止除零

        # 投影到隐藏维度并重塑为多个token
        audio_tokens = self.audio_projection(audio_features)
        audio_tokens = audio_tokens.view(batch_size, self.num_audio_tokens, self.hidden_dim)

        # 可选：使用自注意力增强音频表示
        if self.use_attention:
            audio_tokens_norm = self.norm(audio_tokens)
            attn_output, _ = self.attention(
                audio_tokens_norm,
                audio_tokens_norm,
                audio_tokens_norm
            )
            audio_tokens = audio_tokens + attn_output

        return audio_tokens


class AudioTextFusion(nn.Module):
    """
    音频-文本融合模块
    在后期融合阶段将音频特征与文本特征结合
    """

    def __init__(
        self,
        audio_dim=768,
        text_dim=768,
        hidden_dim=768,
        fusion_method='concat'
    ):
        """
        Args:
            audio_dim: 音频特征维度
            text_dim: 文本特征维度
            hidden_dim: 融合后的隐藏维度
            fusion_method: 融合方法 ('concat', 'add', 'attention')
        """
        super().__init__()

        self.fusion_method = fusion_method

        if fusion_method == 'concat':
            # 拼接后通过线性层
            self.fusion = nn.Linear(audio_dim + text_dim, hidden_dim)
        elif fusion_method == 'add':
            # 相加（需要维度相同）
            assert audio_dim == text_dim, "For 'add' fusion, audio_dim must equal text_dim"
            self.fusion = None
        elif fusion_method == 'attention':
            # 使用交叉注意力
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=8,
                batch_first=True
            )
            self.audio_proj = nn.Linear(audio_dim, hidden_dim)
            self.text_proj = nn.Linear(text_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, audio_features, text_features):
        """
        前向传播

        Args:
            audio_features: 音频特征 [batch_size, audio_dim]
            text_features: 文本特征 [batch_size, seq_len, text_dim]

        Returns:
            fused_features: 融合后的特征
        """
        if self.fusion_method == 'concat':
            # 将音频特征拼接到每个文本token
            batch_size, seq_len, text_dim = text_features.shape
            audio_expanded = audio_features.unsqueeze(1).expand(batch_size, seq_len, -1)
            concat_features = torch.cat([text_features, audio_expanded], dim=-1)
            fused_features = self.fusion(concat_features)

        elif self.fusion_method == 'add':
            # 直接相加（需要维度相同）
            batch_size, seq_len = text_features.shape[:2]
            audio_expanded = audio_features.unsqueeze(1).expand(batch_size, seq_len, -1)
            fused_features = text_features + audio_expanded

        elif self.fusion_method == 'attention':
            # 使用交叉注意力
            audio_proj = self.audio_proj(audio_features).unsqueeze(1)  # [batch, 1, hidden]
            text_proj = self.text_proj(text_features)  # [batch, seq_len, hidden]

            fused_features, _ = self.cross_attention(
                query=text_proj,
                key=audio_proj,
                value=audio_proj
            )
            fused_features = self.norm(fused_features + text_proj)

        return fused_features


class AudioQueryEnhancer(nn.Module):
    """
    音频查询增强器
    使用音频特征增强PDQ输出的查询特征
    """

    def __init__(
        self,
        audio_dim=768,
        query_dim=768,
        num_query_tokens=32
    ):
        """
        Args:
            audio_dim: 音频特征维度
            query_dim: 查询特征维度
            num_query_tokens: 查询token数量
        """
        super().__init__()

        self.num_query_tokens = num_query_tokens

        # 将音频特征投影到查询空间
        self.audio_to_query = nn.Linear(audio_dim, query_dim * num_query_tokens)

        # 门控机制，控制音频对查询的影响程度
        self.gate = nn.Sequential(
            nn.Linear(query_dim * 2, query_dim),
            nn.Sigmoid()
        )

    def forward(self, query_features, audio_features):
        """
        前向传播

        Args:
            query_features: 查询特征 [batch_size, num_query_tokens, query_dim]
            audio_features: 音频特征 [batch_size, audio_dim]

        Returns:
            enhanced_query: 增强后的查询特征
        """
        batch_size = query_features.size(0)

        # 将音频特征转换为查询token
        audio_query = self.audio_to_query(audio_features)
        audio_query = audio_query.view(batch_size, self.num_query_tokens, -1)

        # 门控融合
        concat_features = torch.cat([query_features, audio_query], dim=-1)
        gate = self.gate(concat_features)

        enhanced_query = gate * query_features + (1 - gate) * audio_query

        return enhanced_query
