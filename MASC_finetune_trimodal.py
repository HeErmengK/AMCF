"""
三模态MASC微调脚本
支持图像、文本和音频三种模态
"""

import sys
sys.path.append('Text_encoder')
sys.path.append('PDQ')
sys.path.append('Audio_encoder')

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm
import os
import json
import shutil
from torch.cuda.amp import autocast, GradScaler

from model_trimodal import DQPSA_TriModal
from DQPSA_tri_dataset import DQPSA_TriModal_Dataset, collate_fn_trimodal
# from eval_tools import evaluation  # 暂时注释，evaluation函数未使用


def parse_args():
    parser = argparse.ArgumentParser()

    # 模型相关
    parser.add_argument('--base_model', type=str, default='./Text_encoder/model_best',
                        help='Base model path')
    parser.add_argument('--pretrain_model', type=str,
                        default='./checkpoints/pretrain_ckp/MASC_best_model.pt',
                        help='Pretrained model path')

    # 数据相关
    parser.add_argument('--train_ds', type=str, default='./data/Twitter2015/MASC/train',
                        help='Training dataset path')
    parser.add_argument('--eval_ds', type=str, default='./data/Twitter2015/MASC/dev',
                        help='Evaluation dataset path')
    parser.add_argument('--audio_features', type=str, default=None,
                        help='Audio features pickle file path')

    # 训练参数
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--seed', type=int, default=1000, help='Random seed')
    parser.add_argument('--itc', type=float, default=1.0, help='ITC loss weight')
    parser.add_argument('--itm', type=float, default=1.0, help='ITM loss weight')
    parser.add_argument('--epe', type=float, default=1.0, help='EPE loss weight')

    # 保存相关
    parser.add_argument('--save_path', type=str, default='./checkpoints/MASC_TriModal_2015',
                        help='Model save path')
    parser.add_argument('--epoch', type=int, default=20, help='Number of epochs')
    parser.add_argument('--log_step', type=int, default=1, help='Log every N steps')
    parser.add_argument('--save_step', type=int, default=1000, help='Save every N steps')
    parser.add_argument('--val_step', type=int, default=999999, help='Validate every N steps (disabled by default)')

    # 其他
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--accumulation_steps', type=int, default=2,
                        help='Gradient accumulation steps')
    parser.add_argument('--use_audio', action='store_true', help='Use audio modality')
    parser.add_argument('--max_seq_len', type=int, default=512, help='Max sequence length')
    parser.add_argument('--num_query_token', type=int, default=32,
                        help='Number of query tokens')
    parser.add_argument('--use_amp', action='store_true', help='Use mixed precision training')

    return parser.parse_args()


def setup_model(args):
    """设置模型"""
    config = {
        "text_model": {
            "model_path": args.base_model,
            "tokenizer_path": args.base_model,
            "hidden_size": 768
        },
        "pdq": {
            "hidden_size": 768
        },
        "audio": {
            "use_audio": args.use_audio,
            "audio_dim": 768,
            "num_audio_tokens": 1,
            "use_audio_attention": True
        },
        "loss_weights": {
            "itc": args.itc,
            "itm": args.itm,
            "epe": args.epe
        }
    }

    model = DQPSA_TriModal(config)

    # 加载预训练权重
    if os.path.exists(args.pretrain_model):
        print(f"Loading pretrained model from {args.pretrain_model}")
        checkpoint = torch.load(args.pretrain_model, map_location='cpu')
        model.load_state_dict(checkpoint, strict=False)
        print("Pretrained model loaded successfully")

    return model


def setup_data(args):
    """设置数据加载器"""
    # Tokenizers
    IE_tokenizer = BertTokenizerFast.from_pretrained(args.base_model, local_files_only=True)
    # 使用绝对路径加载PQ tokenizer
    PQ_tokenizer = BertTokenizerFast.from_pretrained('/root/autodl-tmp/DQPSA/bert-base-uncased', local_files_only=True)

    # 训练集
    train_dataset = DQPSA_TriModal_Dataset(
        IE_tokenizer=IE_tokenizer,
        PQ_former_tokenizer=PQ_tokenizer,
        data_path=args.train_ds,
        audio_features_path=args.audio_features if args.use_audio else None,
        max_seq_len=args.max_seq_len,
        num_query_token=args.num_query_token,
        num_audio_tokens=1,  # 音频token数量
        with_label=True,
        use_audio=args.use_audio
    )
    train_dataset.update_data()

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn_trimodal,
        num_workers=2
    )

    # 验证集
    eval_dataset = DQPSA_TriModal_Dataset(
        IE_tokenizer=IE_tokenizer,
        PQ_former_tokenizer=PQ_tokenizer,
        data_path=args.eval_ds,
        audio_features_path=args.audio_features if args.use_audio else None,
        max_seq_len=args.max_seq_len,
        num_query_token=args.num_query_token,
        num_audio_tokens=1,  # 音频token数量
        with_label=True,
        use_audio=args.use_audio
    )
    eval_dataset.update_data()

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_trimodal,
        num_workers=2
    )

    return train_loader, eval_loader, IE_tokenizer, PQ_tokenizer


def train_epoch(model, train_loader, eval_loader, optimizer, scheduler, args, epoch, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    # 使用混合精度训练
    use_amp = getattr(args, 'use_amp', False)
    scaler = GradScaler() if use_amp else None

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for step, batch in enumerate(progress_bar):
        # 将数据移到设备（递归处理嵌套字典）
        def move_to_device(obj, device):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif isinstance(obj, dict):
                return {k: move_to_device(v, device) for k, v in obj.items()}
            else:
                return obj

        batch = move_to_device(batch, device)

        # 前向传播（使用混合精度）
        if use_amp:
            with autocast():
                outputs = model(batch)
                loss = outputs.total_loss

                # 梯度累积
                if args.accumulation_steps > 1:
                    loss = loss / args.accumulation_steps
        else:
            outputs = model(batch)
            loss = outputs.total_loss

            # 梯度累积
            if args.accumulation_steps > 1:
                loss = loss / args.accumulation_steps

        # 反向传播
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += loss.item() * args.accumulation_steps

        # 更新参数
        if (step + 1) % args.accumulation_steps == 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # 日志
        if step % args.log_step == 0:
            progress_bar.set_postfix({'loss': total_loss / (step + 1)})

        # 验证
        if step % args.val_step == 0 and step > 0:
            avg_f1 = evaluate(model, eval_loader, device, use_amp)
            print(f"Step {step}, Avg F1: {avg_f1:.4f}")
            # 清理显存
            torch.cuda.empty_cache()
            model.train()

        # 保存
        if step % args.save_step == 0 and step > 0:
            save_path = f"{args.save_path}/checkpoint_epoch{epoch}_step{step}.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")

    return total_loss / len(train_loader)


@torch.no_grad()
def evaluate(model, eval_loader, device, use_amp=False):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []

    for batch in tqdm(eval_loader, desc="Evaluating"):
        # 将数据移到设备（递归处理嵌套字典）
        def move_to_device(obj, device):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif isinstance(obj, dict):
                return {k: move_to_device(v, device) for k, v in obj.items()}
            else:
                return obj

        batch = move_to_device(batch, device)

        # 前向传播（使用混合精度）
        if use_amp:
            with autocast():
                outputs = model(batch)
        else:
            outputs = model(batch)

        # 这里需要根据你的任务进行评估
        # 示例：提取预测的span和标签
        # 你需要根据实际情况修改这部分

        # 假设我们有标签数据
        if 'label_data' in batch:
            all_labels.extend(batch['label_data'])

    # 计算F1分数
    # 这里需要调用你的评估函数
    # avg_f1 = evaluation(all_preds, all_labels)

    # 暂时返回占位值
    return 0.0


def main():
    args = parse_args()

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 创建保存目录
    os.makedirs(args.save_path, exist_ok=True)

    # 设置模型
    model = setup_model(args)
    model = model.to(device)

    # 设置数据
    train_loader, eval_loader, IE_tokenizer, PQ_tokenizer = setup_data(args)

    # 设置优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # 设置学习率调度器
    total_steps = len(train_loader) * args.epoch // args.accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # 训练循环
    best_f1 = 0.0

    for epoch in range(args.epoch):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{args.epoch}")
        print(f"{'='*50}")

        # 训练
        avg_loss = train_epoch(
            model, train_loader, eval_loader, optimizer, scheduler, args, epoch + 1, device
        )
        print(f"Epoch {epoch + 1} - Average Loss: {avg_loss:.4f}")

        # 评估
        avg_f1 = evaluate(model, eval_loader, device, args.use_amp)
        print(f"Epoch {epoch + 1} - Average F1: {avg_f1:.4f}")

        # 清理显存
        torch.cuda.empty_cache()

        # 保存最佳模型
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_model_path = os.path.join(args.save_path, f"best_f1:{avg_f1:.3f}.pt")
            torch.save(model.state_dict(), best_model_path)
            print(f"Best model saved with F1: {best_f1:.4f}")

        # 保存epoch模型
        epoch_model_path = os.path.join(args.save_path, f"epoch_{epoch + 1}.pt")
        torch.save(model.state_dict(), epoch_model_path)

    print(f"\nTraining completed! Best F1: {best_f1:.4f}")


if __name__ == '__main__':
    main()
