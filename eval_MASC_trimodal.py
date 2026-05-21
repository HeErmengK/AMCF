"""
三模态MASC评估脚本
适配DQPSA_TriModal模型
"""

import sys
sys.path.append('Text_encoder')
sys.path.append('PDQ')
sys.path.append('Audio_encoder')

import torch
import argparse
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast
from tqdm import tqdm

from model_trimodal import from_pretrained
from DQPSA_tri_dataset import DQPSA_TriModal_Dataset, collate_fn_trimodal


def get_span_for_eval(start_list, end_list):
    """从start和end位置列表生成span列表"""
    text_span = []
    if len(start_list) == 0 or len(end_list) == 0:
        return []
    i = 0
    j = 0
    while i < len(start_list) and j < len(end_list):
        if start_list[i] <= end_list[j]:
            text_span.append([start_list[i], end_list[j]])
            i += 1
        else:
            j += 1
    return text_span


def get_best_pred_span(span_pred):
    """获取最佳预测span（最大概率）"""
    best_span_index = torch.argmax(span_pred)
    index_1d = best_span_index // span_pred.shape[-1]
    index_2d = best_span_index - index_1d * span_pred.shape[-1]
    best_pred_span = [[int(index_1d), int(index_2d)]]
    return best_pred_span


def tokens2text(tokenizer, pred_tokens):
    """将token转换为文本"""
    pred_entities = [tokenizer.decode(x) for x in pred_tokens]
    for x in pred_entities:
        x = x.replace("[PAD]", "")
    return pred_entities


def get_split_tokens(token_ids, span_list):
    """根据span列表切分tokens"""
    tokens = []
    for span in span_list:
        token = token_ids[span[0]:span[1] + 1]
        tokens.append(token)
    return tokens


def compute_metric(total_correct, total_label, total_pred):
    """计算Precision, Recall, F1"""
    precision = total_correct / total_pred if total_pred > 0 else 0.0
    recall = total_correct / total_label if total_label > 0 else 0.0
    f1 = (2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_MASC_trimodal(model, dataloader, limit=0.5, device='cuda'):
    """
    评估三模态MASC模型

    Args:
        model: 三模态DQPSA模型
        dataloader: 数据加载器
        limit: 概率阈值
        device: 设备

    Returns:
        total_correct, total_label, total_pred
    """
    model.to(device)
    model.eval()

    total_correct = 0
    total_label = 0
    total_pred = 0

    IE_tokenizer = model.tokenizer

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 将数据移到设备
            def move_to_device(obj, device):
                if isinstance(obj, torch.Tensor):
                    return obj.to(device)
                elif isinstance(obj, dict):
                    return {k: move_to_device(v, device) for k, v in obj.items()}
                else:
                    return obj

            batch = move_to_device(batch, device)

            # 前向传播
            output = model(batch, no_its_and_itm=True)

            # 获取预测和标签
            start_ids = batch["start_ids"].float()
            end_ids = batch["end_ids"].float()
            span_pred = output.span_prob.float()

            # 应用阈值
            span_pred[span_pred < limit] = 0
            texts = batch["IE_inputs"]['input_ids']

            batch_size = batch["image_embeds"].size()[0]

            for i in range(batch_size):
                # 获取真实标签spans（已经是绝对位置，包含offset）
                start_ids_list = torch.nonzero(start_ids[i])
                end_ids_list = torch.nonzero(end_ids[i])
                label_spans = get_span_for_eval(start_ids_list, end_ids_list)

                # 获取预测spans（也是绝对位置）
                pred_spans = get_best_pred_span(span_pred[i])

                # 注意：label_spans和pred_spans都是绝对位置
                # 不需要减去offset，直接比较即可
                total_label += len(label_spans)
                total_pred += len(pred_spans)

                # 检查预测是否正确
                for span in pred_spans:
                    if span in label_spans:
                        total_correct += 1

    model.train()
    return torch.tensor(total_correct), torch.tensor(total_label), torch.tensor(total_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--MASC_model', type=str, required=True,
                        help='三模态MASC模型路径')
    parser.add_argument('--test_ds', type=str, required=True,
                        help='测试数据集路径')
    parser.add_argument('--base_model', type=str,
                        default='/root/autodl-tmp/DQPSA/Text_encoder/model_best',
                        help='Base model路径')
    parser.add_argument('--limit', type=float, default=0.5,
                        help='概率阈值')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='设备')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--use_audio', action='store_true',
                        help='是否使用音频')
    parser.add_argument('--audio_features', type=str, default=None,
                        help='音频特征pickle文件路径')

    args = parser.parse_args()

    print(f"Loading model from {args.MASC_model}")

    # 加载模型
    model = from_pretrained(args.MASC_model)

    # 设置数据
    IE_tokenizer = BertTokenizerFast.from_pretrained(args.base_model, local_files_only=True)
    PQ_tokenizer = BertTokenizerFast.from_pretrained('/root/autodl-tmp/DQPSA/bert-base-uncased',
                                                     local_files_only=True)

    # 音频特征路径
    audio_features_path = args.audio_features
    if args.use_audio and audio_features_path is None:
        # 默认路径
        audio_features_path = './Audio/twitter2015/audio_features/test_audio_features.pkl'
        print(f"Using default audio features path: {audio_features_path}")
    elif args.use_audio:
        print(f"Using audio features from: {audio_features_path}")

    # 测试数据集
    test_dataset = DQPSA_TriModal_Dataset(
        IE_tokenizer=IE_tokenizer,
        PQ_former_tokenizer=PQ_tokenizer,
        data_path=args.test_ds,
        audio_features_path=audio_features_path,
        max_seq_len=512,
        num_query_token=32,
        num_audio_tokens=1,
        with_label=False,
        use_audio=args.use_audio
    )
    test_dataset.update_data()

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_trimodal,
        num_workers=2
    )

    print(f"Test dataset size: {len(test_dataset)}")

    # 评估
    print(f"Evaluating with limit={args.limit}...")
    correct, label, pred = evaluate_MASC_trimodal(
        model, test_loader, limit=args.limit, device=args.device
    )

    # 计算指标
    precision, recall, f1 = compute_metric(correct, label, pred)

    print(f"\n{'='*70}")
    print(f"Correct: {correct}, Label: {label}, Prediction: {pred}")
    print(f"Precision: {100*precision:.3f}, Recall: {100*recall:.3f}, F1: {100*f1:.3f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
