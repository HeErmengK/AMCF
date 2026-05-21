"""
音频特征提取脚本
使用HuBERT预训练模型从MP3文件中提取音频特征
"""

import os
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm
from transformers import HubertModel, Wav2Vec2FeatureExtractor
import pickle
import numpy as np
import argparse


def load_audio(audio_path, target_sample_rate=16000):
    """
    加载音频文件并重采样到目标采样率

    Args:
        audio_path: 音频文件路径
        target_sample_rate: 目标采样率（HuBERT使用16kHz）

    Returns:
        audio: 音频波形张量
    """
    try:
        waveform, sample_rate = torchaudio.load(audio_path)

        # 转换为单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 重采样到16kHz（HuBERT的要求）
        if sample_rate != target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=target_sample_rate
            )
            waveform = resampler(waveform)

        return waveform.squeeze(0)  # 移除batch维度
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None


def extract_audio_features(model, feature_extractor, audio_path, device='cuda'):
    """
    使用HuBERT模型提取音频特征

    Args:
        model: HuBERT模型
        feature_extractor: 特征提取器
        audio_path: 音频文件路径
        device: 设备

    Returns:
        features: 音频特征 (numpy array)
    """
    # 加载音频
    waveform = load_audio(audio_path)
    if waveform is None:
        return None

    # 使用特征提取器预处理音频
    inputs = feature_extractor(
        waveform.numpy(),
        sampling_rate=16000,
        return_tensors="pt"
    ).to(device)

    # 提取特征
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        # 使用最后一层隐藏状态作为特征
        # outputs.last_hidden_state: [batch_size, sequence_length, hidden_size]
        features = outputs.last_hidden_state  # [1, seq_len, 768]

        # 平均池化到固定维度
        # 或者取第一个token（类似BERT的[CLS]）
        features = features.mean(dim=1).squeeze(0)  # [hidden_size]

    return features.cpu().numpy()


def extract_and_save_features(audio_dir, output_dir, model_name='facebook/hubert-large', split='train'):
    """
    提取音频特征并保存为pickle文件

    Args:
        audio_dir: 音频文件目录
        output_dir: 输出目录
        model_name: HuBERT模型名称
        split: 数据集划分（train/dev/test）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载HuBERT模型和特征提取器
    print(f"Loading HuBERT model: {model_name}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name).to(device)
    model.eval()

    # 获取音频文件列表
    audio_path = os.path.join(audio_dir, split)
    audio_files = sorted([f for f in os.listdir(audio_path) if f.endswith('.mp3')])

    print(f"Found {len(audio_files)} audio files in {audio_path}")

    # 提取特征
    audio_features = []
    failed_files = []

    for audio_file in tqdm(audio_files, desc=f"Extracting {split} audio features"):
        audio_file_path = os.path.join(audio_path, audio_file)

        # 提取特征
        features = extract_audio_features(
            model, feature_extractor, audio_file_path, device
        )

        if features is not None:
            # 保存特征和对应的文件名
            audio_features.append({
                'audio_file': audio_file,
                'audio_feature': features
            })
        else:
            failed_files.append(audio_file)

    # 保存为pickle文件
    output_file = os.path.join(output_dir, f'{split}_audio_features.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump(audio_features, f)

    print(f"\nSaved {len(audio_features)} audio features to {output_file}")
    if failed_files:
        print(f"Failed to extract {len(failed_files)} files: {failed_files[:5]}...")


def main():
    parser = argparse.ArgumentParser(description='Extract audio features using HuBERT')
    parser.add_argument('--audio_dir', type=str, default='音频/twitter2015/audio',
                        help='Audio files directory')
    parser.add_argument('--output_dir', type=str, default='音频/twitter2015/audio_features',
                        help='Output directory for extracted features')
    parser.add_argument('--model_name', type=str, default='facebook/hubert-large',
                        help='HuBERT model name (facebook/hubert-base or facebook/hubert-large)')
    parser.add_argument('--splits', type=str, nargs='+', default=['train', 'dev', 'test'],
                        help='Dataset splits to process')

    args = parser.parse_args()

    # 处理每个数据集划分
    for split in args.splits:
        print(f"\n{'='*50}")
        print(f"Processing {split} split")
        print(f"{'='*50}")
        extract_and_save_features(
            audio_dir=args.audio_dir,
            output_dir=args.output_dir,
            model_name=args.model_name,
            split=split
        )

    print("\n✅ Audio feature extraction completed!")


if __name__ == '__main__':
    main()
