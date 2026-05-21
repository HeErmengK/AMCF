"""
三模态（图像+文本+音频）数据集
支持DQPSA模型的音频扩展
"""

import torch
import sys
sys.path.append('Text_encoder')
sys.path.append('PDQ')
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
import os
import pickle
import json
from tqdm import tqdm


def get_span(target, input_ids, tokenizer):
    """在input_ids中查找目标字符串的起始和结束位置"""
    tgt_tokens = tokenizer.encode(target, add_special_tokens=False)
    tgt_token_len = len(tgt_tokens)
    input_ids_list = input_ids.tolist()
    start_pos = []
    end_pos = []
    for i in range(len(input_ids_list) - tgt_token_len + 1):
        if input_ids_list[i:i+tgt_token_len] == tgt_tokens:
            start_pos.append(i)
            end_pos.append(i + tgt_token_len - 1)
    return start_pos, end_pos


class DQPSA_TriModal_Dataset(Dataset):
    """
    三模态DQPSA数据集
    支持图像、文本和音频三种模态
    """

    def __init__(
        self,
        IE_tokenizer,
        PQ_former_tokenizer,
        data_path,
        audio_features_path=None,
        max_seq_len=512,
        num_query_token=32,
        num_audio_tokens=1,
        SEP_token_id=2,
        split_token_id=187284,
        set_size=10,
        with_label=False,
        with_prompt_mask=True,
        use_audio=True
    ):
        """
        Args:
            IE_tokenizer: 信息提取tokenizer
            PQ_former_tokenizer: PQ-former tokenizer
            data_path: 数据文件路径
            audio_features_path: 音频特征文件路径（pickle文件）
            max_seq_len: 最大序列长度
            num_query_token: 查询token数量
            num_audio_tokens: 音频token数量（使用音频时需要考虑）
            SEP_token_id: SEP token ID
            split_token_id: 分隔符token ID
            set_size: 每次加载的数据集大小
            with_label: 是否加载标签
            with_prompt_mask: 是否使用prompt mask
            use_audio: 是否使用音频模态
        """
        super().__init__()

        # 初始化数据
        self.data = []
        filelist = os.listdir(data_path)
        data_filelist = [x for x in filelist if x.endswith("pkl")]
        self.data_path = [os.path.join(data_path, fl) for fl in data_filelist]

        label_filelist = [x for x in filelist if x.endswith("json")]
        label_filelist = [os.path.join(data_path, fl) for fl in label_filelist]

        print(f"Found {len(self.data_path)} data files")

        self.set_size = set_size
        self.max_seq_len = max_seq_len
        self.num_query_token = num_query_token
        self.num_audio_tokens = num_audio_tokens
        self.PQ_former_tokenizer = PQ_former_tokenizer
        self.IE_tokenizer = IE_tokenizer
        self.SEP_token_id = SEP_token_id
        self.split_token_id = split_token_id
        self.current_data_index = 0
        self.with_label = with_label
        self.with_prompt_mask = with_prompt_mask
        self.use_audio = use_audio

        # 加载标签数据
        if with_label:
            self.label_data = []
            for x in label_filelist:
                with open(x, "r") as f:
                    temp = json.load(f)
                    self.label_data.extend(temp)
        else:
            self.label_data = None

        # 加载音频特征
        self.audio_features_dict = {}
        if use_audio and audio_features_path is not None:
            self.load_audio_features(audio_features_path)

    def load_audio_features(self, audio_features_path):
        """
        加载预提取的音频特征

        Args:
            audio_features_path: 音频特征pickle文件路径
        """
        print(f"Loading audio features from {audio_features_path}")
        with open(audio_features_path, 'rb') as f:
            audio_data = pickle.load(f)

        # 保存原始列表（按索引访问）
        self.audio_features_list = []
        # 同时构建字典（按文件名访问）
        self.audio_features_dict = {}

        # 处理两种格式：dict格式和直接numpy数组格式
        for item in audio_data:
            if isinstance(item, dict):
                # dict格式: {'audio_file': 'xxx', 'audio_feature': array}
                audio_file = item['audio_file']
                audio_feature = item['audio_feature']
                self.audio_features_list.append(audio_feature)
                self.audio_features_dict[audio_file] = audio_feature
            elif isinstance(item, np.ndarray):
                # 直接是numpy数组
                self.audio_features_list.append(item)
            else:
                # 其他格式，添加零向量占位
                self.audio_features_list.append(np.zeros(768, dtype=np.float32))

        print(f"Loaded {len(self.audio_features_list)} audio features")

    def update_data(self):
        """更新数据集"""
        set_size = self.set_size
        start_idx = self.current_data_index
        end_idx = start_idx + set_size if start_idx + set_size < len(self.data_path) + 1 else len(self.data_path)
        current_data = self.data_path[start_idx:end_idx]
        self.data = []
        for path in tqdm(current_data, desc="Data loading"):
            with open(path, 'rb') as f:
                temp = pickle.load(f)
                self.data.extend(temp)
        self.current_data_index = end_idx
        print(f"Current index: {self.current_data_index}")

        # 同步 label_data 的长度与 data 一致
        if self.with_label and self.label_data is not None:
            data_len = len(self.data)
            # 截断 label_data 以匹配 data 的长度
            if len(self.label_data) > data_len:
                self.label_data = self.label_data[:data_len]

    def is_end(self):
        """检查是否到达数据集末尾"""
        return self.current_data_index == len(self.data_path)

    def reset(self):
        """重置数据集索引"""
        self.current_data_index = 0

    def __getitem__(self, index):
        """
        获取单个样本

        Returns:
            tuple: (image_feature, query_inputs, answer_inputs, IE_inputs,
                    start_ids, end_ids, label, prompt_mask, audio_feature)
        """
        # 图像特征
        image_feature = torch.from_numpy(self.data[index]["image_feature"])

        # 查询输入（用于PDQ）
        query_inputs = self.PQ_former_tokenizer(
            self.data[index]["query_input"],
            padding="max_length",
            truncation=True,
            max_length=self.num_query_token,
            return_tensors="pt",
            add_special_tokens=False
        )["input_ids"][0]

        # 回答输入
        answer_inputs = self.PQ_former_tokenizer(
            self.data[index]["answer_input"],
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt"
        )
        answer_inputs = {
            "input_ids": answer_inputs["input_ids"],
            "attention_mask": answer_inputs["attention_mask"]
        }

        # 信息提取输入（用于文本编码器）
        # 计算文本最大长度：总长度 - query_tokens - (audio_tokens if used)
        text_max_len = self.max_seq_len - self.num_query_token
        if self.use_audio:
            text_max_len -= self.num_audio_tokens

        IE_inputs = self.IE_tokenizer(
            text=self.data[index]["query_input"],
            text_pair=self.data[index]["text_input"].replace(" ###", ","),
            padding="max_length",
            truncation=True,
            max_length=text_max_len,
            add_special_tokens=True,
        )
        IE_inputs["input_ids"] = [
            self.SEP_token_id if x == self.split_token_id else x
            for x in IE_inputs["input_ids"]
        ]
        IE_inputs["input_ids"] = torch.tensor(IE_inputs["input_ids"]).int()
        IE_inputs["attention_mask"] = torch.tensor(IE_inputs["attention_mask"]).int()
        IE_inputs = {
            "input_ids": IE_inputs["input_ids"],
            "attention_mask": IE_inputs["attention_mask"]
        }

        # 起始和结束位置标签
        start_ids = torch.zeros(self.max_seq_len).int()
        end_ids = torch.zeros(self.max_seq_len).int()

        if isinstance(self.data[index]["target"], list):
            for i in self.data[index]["target"]:
                start_pos_list, end_pos_list = get_span(
                    target=i,
                    input_ids=IE_inputs["input_ids"],
                    tokenizer=self.IE_tokenizer
                )
                for i in range(len(start_pos_list)):
                    if (not start_ids[start_pos_list[i] + self.num_query_token] == 1) and \
                       (not end_ids[end_pos_list[i] + self.num_query_token] == 1):
                        start_ids[start_pos_list[i] + self.num_query_token] = 1
                        end_ids[end_pos_list[i] + self.num_query_token] = 1
        else:
            start_pos_list, end_pos_list = get_span(
                self.data[index]["target"],
                input_ids=IE_inputs["input_ids"],
                tokenizer=self.IE_tokenizer
            )
            for start_pos in start_pos_list:
                start_ids[start_pos + self.num_query_token] = 1
            for end_pos in end_pos_list:
                end_ids[end_pos + self.num_query_token] = 1

        # 构建结果元组
        res = [image_feature, query_inputs, answer_inputs, IE_inputs, start_ids, end_ids]

        # 添加标签
        if self.with_label and self.label_data is not None and index < len(self.label_data):
            res.append(self.label_data[index])
        else:
            res.append(None)

        # 添加prompt mask
        if self.with_prompt_mask:
            if "[ positive, neutral, negative ]" in self.data[index]["query_input"]:
                prompt_target = "[ positive, neutral, negative ]"
            else:
                # MATE任务：使用query_input的前50个字符作为prompt（避免覆盖整个序列）
                # 这样可以提供引导信息，又不会导致prompt_mask过大
                query_text = self.data[index]["query_input"]
                prompt_target = query_text[:50] if len(query_text) > 50 else query_text

            prompt_mask = torch.zeros(self.max_seq_len, self.max_seq_len).int()
            prompt_start_list, prompt_end_list = get_span(
                prompt_target,
                input_ids=IE_inputs["input_ids"],
                tokenizer=self.IE_tokenizer
            )
            for start_pos, end_pos in zip(prompt_start_list, prompt_end_list):
                prompt_mask[
                    start_pos + self.num_query_token:end_pos + self.num_query_token + 1,
                    start_pos + self.num_query_token:end_pos + self.num_query_token + 1
                ] = 1
            res.append(prompt_mask)
        else:
            res.append(None)

        # 添加音频特征
        if self.use_audio:
            # 从音频文件名生成特征
            # 假设数据中有audio_file字段，或者根据索引生成
            audio_feature = self.get_audio_feature(index)
            res.append(audio_feature)
        else:
            res.append(None)

        return tuple(res)

    def get_audio_feature(self, index):
        """
        获取音频特征

        Args:
            index: 数据索引

        Returns:
            audio_feature: 音频特征张量
        """
        # 方法1：从数据中获取音频文件名并匹配（最可靠）
        if 'audio_file' in self.data[index]:
            audio_file = self.data[index]['audio_file']
            if audio_file in self.audio_features_dict:
                audio_feature_numpy = self.audio_features_dict[audio_file]
                return torch.from_numpy(audio_feature_numpy)

        # 方法2：尝试按索引访问（备用方案，只在数据顺序完全一致时有效）
        if hasattr(self, 'audio_features_list') and index < len(self.audio_features_list):
            audio_feature_numpy = self.audio_features_list[index]
            return torch.from_numpy(audio_feature_numpy)

        # 都找不到，返回零向量
        audio_feature = torch.zeros(768, dtype=torch.float32)  # HuBERT特征维度
        return audio_feature

    def __len__(self):
        return len(self.data)


def collate_fn_trimodal(batch):
    """
    三模态数据的collate函数

    Args:
        batch: 批量数据

    Returns:
        sample: 整理后的样本字典
    """
    # 基础模态数据
    image_embeds = torch.stack([b[0] for b in batch], dim=0)
    query_inputs = torch.stack([b[1] for b in batch], dim=0)
    answer_inputs = {
        "input_ids": torch.stack([b[2]["input_ids"][0] for b in batch], dim=0),
        "attention_mask": torch.stack([b[2]["attention_mask"][0] for b in batch], dim=0)
    }
    IE_inputs = {
        "input_ids": torch.stack([b[3]["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b[3]["attention_mask"] for b in batch], dim=0)
    }
    start_ids = torch.stack([b[4] for b in batch], dim=0)
    end_ids = torch.stack([b[5] for b in batch], dim=0)

    sample = {
        "image_embeds": image_embeds,
        "query_inputs": query_inputs,
        "answer_inputs": answer_inputs,
        "IE_inputs": IE_inputs,
        "start_ids": start_ids,
        "end_ids": end_ids
    }

    # 标签数据（索引6）
    try:
        if batch[0][6] is not None:
            label_data = [x[6] for x in batch]
            sample["label_data"] = label_data
    except:
        pass

    # Prompt mask（索引7）
    if batch[0][7] is not None:
        prompt_mask = torch.stack([b[7] for b in batch], dim=0)
        sample["prompt_mask"] = prompt_mask

    # 音频特征（索引8）
    if batch[0][8] is not None:
        audio_features = torch.stack([b[8] for b in batch], dim=0)
        sample["audio_features"] = audio_features

    return sample
