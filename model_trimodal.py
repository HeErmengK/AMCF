"""
三模态DQPSA模型
支持图像、文本和音频三种模态的基于方面的情感分析
"""

import sys
# 添加绝对路径
sys.path.append('/root/projects/DQPSA/Text_encoder')
sys.path.append('/root/projects/DQPSA/PDQ')
sys.path.append('/root/projects/DQPSA/Audio_encoder')
from transformers import BertTokenizerFast
from Text_encoder.sparse_attn_model import Text_encoder_with_epe
from PDQ.PDQ import PDQ
from transformers.utils import ModelOutput
from typing import Optional, Tuple
import torch.nn as nn
import torch
from Audio_encoder.audio_adapter import AudioAdapter


class DQPSA_TriModal_Output(ModelOutput):
    """三模态DQPSA模型输出"""
    total_loss: Optional[torch.FloatTensor] = None
    loss_bce: Optional[torch.FloatTensor] = None
    loss_fsl: Optional[torch.FloatTensor] = None
    loss_itm: Optional[torch.FloatTensor] = None
    loss_itc: Optional[torch.FloatTensor] = None
    loss_epe: Optional[torch.FloatTensor] = None
    start_prob: torch.FloatTensor = None
    end_prob: torch.FloatTensor = None


def get_pred_span(start_ids, end_ids):
    """从预测的起始和结束位置提取文本span"""
    start_list = torch.nonzero(start_ids)
    end_list = torch.nonzero(end_ids)
    start_list = [x[0] - 32 for x in start_list]
    end_list = [x[0] - 32 + 1 for x in end_list]
    text_span = []
    if len(start_list) == 0 or len(end_list) == 0:
        return []
    i = 0
    j = 0
    while i < len(start_list) and j < len(end_list):
        if start_list[i] < end_list[j]:
            text_span.append([start_list[i], start_list[i]])
            i += 1
        else:
            j += 1
    return text_span


def build_tokenizer(tokenizer_path):
    """构建tokenizer"""
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    return tokenizer


class DQPSA_TriModal(nn.Module):
    """
    三模态DQPSA模型
    整合图像、文本和音频三种模态
    """

    def __init__(self, config):
        """
        Args:
            config: 配置字典，包含：
                - text_model: 文本模型配置
                - pdq: PDQ模块配置
                - audio: 音频模块配置
                - loss_weights: 损失权重
        """
        super().__init__()

        # PDQ模块（处理图像）
        self.pdq = PDQ()

        # 文本编码器
        self.text_encoder = Text_encoder_with_epe.from_pretrained(
            config['text_model']["model_path"]
        )
        self.tokenizer = build_tokenizer(config["text_model"]["tokenizer_path"])

        # 音频适配器（将音频特征融合到查询特征中）
        self.use_audio = config.get("audio", {}).get("use_audio", True)
        if self.use_audio:
            Qformer_hidden_size = config["pdq"]["hidden_size"]
            audio_dim = config.get("audio", {}).get("audio_dim", 768)

            self.audio_adapter = AudioAdapter(
                audio_dim=audio_dim,
                hidden_dim=Qformer_hidden_size,
                num_audio_tokens=config.get("audio", {}).get("num_audio_tokens", 1),
                use_attention=config.get("audio", {}).get("use_audio_attention", True)
            )

        # 投影层：将PDQ输出投影到文本编码器维度
        Qformer_hidden_size = config["pdq"]["hidden_size"]
        text_hidden_size = config["text_model"]["hidden_size"]
        self.FSUIE_proj = nn.Linear(Qformer_hidden_size, text_hidden_size)

        # 损失权重
        self.itc_weight = config["loss_weights"]["itc"]
        self.itm_weight = config["loss_weights"]["itm"]
        self.epe_weight = config["loss_weights"]["epe"]

        self.dropout_layer = nn.Dropout()

    def forward(self, samples, no_its_and_itm=False):
        """
        前向传播

        Args:
            samples: 输入样本字典，包含：
                - image_embeds: 图像特征
                - query_inputs: 查询输入
                - answer_inputs: 回答输入
                - IE_inputs: 信息提取输入
                - start_ids: 起始位置标签
                - end_ids: 结束位置标签
                - audio_features: 音频特征（可选）
            no_its_and_itm: 是否跳过ITC和ITM损失

        Returns:
            DQPSA_TriModal_Output: 模型输出
        """
        # PDQ处理图像
        PQformer_outputs = self.pdq(samples, no_its_and_itm)

        # 获取查询特征
        query_outputs = self.FSUIE_proj(PQformer_outputs.FSUIE_inputs)

        # 如果有音频特征，融合音频信息
        if self.use_audio and "audio_features" in samples:
            audio_features = samples["audio_features"]

            # 使用音频适配器将音频特征转换为token
            audio_tokens = self.audio_adapter(audio_features)

            # 将音频token与查询特征融合
            # 方法1：拼接音频token到查询特征
            query_outputs = torch.cat([query_outputs, audio_tokens], dim=1)
        else:
            # 如果没有音频，使用原始查询特征
            pass

        query_outputs = self.dropout_layer(query_outputs)

        # 准备文本编码器输入
        text_attn = torch.ones(query_outputs.size()[:-1], dtype=torch.long).to(query_outputs.device)
        text_input_ids = samples['IE_inputs']['input_ids']
        text_att_mask = samples['IE_inputs']['attention_mask']
        start_ids = samples["start_ids"]
        end_ids = samples["end_ids"]
        prompt_mask = samples.get("prompt_mask", None)

        text_encoder_atts = torch.cat([text_attn, text_att_mask], dim=1)

        # 获取文本嵌入
        text_inputs_embeds = self.text_encoder.encoder.embeddings(input_ids=text_input_ids)

        # 拼接查询特征和文本嵌入
        text_inputs_embeds = torch.cat([query_outputs, text_inputs_embeds], dim=1)

        # 通过文本编码器
        FSUIE_outputs = self.text_encoder(
            inputs_embeds=text_inputs_embeds,
            attention_mask=text_encoder_atts,
            start_positions=start_ids,
            end_positions=end_ids,
            prompt_mask=prompt_mask
        )

        # 计算总损失
        total_loss = (
            self.itc_weight * PQformer_outputs.loss_itc
            + self.itm_weight * PQformer_outputs.loss_itm
            + self.epe_weight * FSUIE_outputs.loss_epe
        )

        return DQPSA_TriModal_Output(
            total_loss=total_loss,
            loss_epe=FSUIE_outputs.loss_epe,
            loss_itm=PQformer_outputs.loss_itm,
            loss_itc=PQformer_outputs.loss_itc,
            span_prob=FSUIE_outputs.span_prob,
            span_logits=FSUIE_outputs.span_logits
        )


def from_pretrained(path, config=None):
    """
    加载预训练模型

    Args:
        path: 模型路径
        config: 配置字典（可选）

    Returns:
        model: 三模态DQPSA模型
    """
    if config is None:
        # 默认配置
        config = {
            "text_model": {
                "model_path": "/root/autodl-tmp/DQPSA/Text_encoder/model_best",
                "tokenizer_path": "/root/autodl-tmp/DQPSA/Text_encoder/model_best",
                "hidden_size": 768
            },
            "pdq": {
                "hidden_size": 768
            },
            "audio": {
                "use_audio": True,
                "audio_dim": 768,
                "num_audio_tokens": 1,
                "use_audio_attention": True
            },
            "loss_weights": {
                "itc": 1.0,
                "itm": 1.0,
                "epe": 1.0
            },
            "rand_seed": 0,
            "lr": 5e-5
        }

    model = DQPSA_TriModal(config)
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint, strict=False)
    print(f"Loading model finished from {path}")

    # 添加tokenizer属性（用于评估）
    from transformers import BertTokenizerFast
    model.tokenizer = BertTokenizerFast.from_pretrained(
        config["text_model"]["tokenizer_path"],
        local_files_only=True
    )

    return model


# 保持向后兼容的别名
DQPSA = DQPSA_TriModal
