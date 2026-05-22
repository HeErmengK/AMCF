import os
import torch
import librosa
import numpy as np
from tqdm import tqdm
import pickle
import argparse


def load_audio_librosa(audio_path, target_sample_rate=16000):
    """
    Args:
        audio_path: 音频文件路径
        target_sample_rate: 目标采样率

    Returns:
        audio: 音频波形numpy数组，如果失败返回None
    """
    try:
        # 使用librosa加载，自动转单声道，重采样到16000Hz
        audio, sr = librosa.load(audio_path, sr=target_sample_rate, mono=True)
        return audio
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
        features: 音频特征 (numpy array)，失败返回None
    """
    # 加载音频
    audio = load_audio_librosa(audio_path)
    if audio is None:
        return None

    # 使用特征提取器预处理音频
    try:
        inputs = feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).to(device)

        # 提取特征
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            # 使用最后一层隐藏状态
            features = outputs.last_hidden_state

            # 平均池化到固定维度
            features = features.mean(dim=1).squeeze(0)

        return features.cpu().numpy()
    except Exception as e:
        print(f"Error extracting features from {audio_path}: {e}")
        return None


def extract_and_save_features(audio_dir, output_dir, model_name='facebook/hubert-base', split='train'):
    """
    提取音频特征并保存为pickle文件

    Args:
        audio_dir: 音频文件目录
        output_dir: 输出目录
        model_name: HuBERT模型名称
        split: 数据集划分（train/dev/test）
    """
    from transformers import HubertModel, Wav2Vec2FeatureExtractor

    print(f"Loading HuBERT model: {model_name}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name).to(device)
    model.eval()

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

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

    if len(failed_files) > len(audio_files) * 0.1:
        print(f"\n⚠️  WARNING: {len(failed_files)}/{len(audio_files)} files failed to extract!")
        print(f"Failed files: {failed_files[:10]}")
    else:
        print(f"✅ Success rate: {len(audio_features)}/{len(audio_files)} ({100*len(audio_features)/len(audio_files):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='Extract audio features using HuBERT and librosa')
    parser.add_argument('--audio_dir', type=str,
                        help='Audio files directory')
    parser.add_argument('--output_dir', type=str,
                        help='Output directory for extracted features')
    parser.add_argument('--model_name', type=str, default='facebook/hubert-base',
                        help='HuBERT model name')
    parser.add_argument('--splits', type=str, nargs='+', default=['train', 'dev', 'test'],
                        help='Dataset splits to process')

    args = parser.parse_args()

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
