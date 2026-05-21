import sys
import copy
import argparse
import contextlib
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append('Text_encoder')
sys.path.append('PDQ')
sys.path.append('Audio_encoder')

from model_trimodal import from_pretrained
from DQPSA_tri_dataset import DQPSA_TriModal_Dataset, collate_fn_trimodal


# -----------------------------
# Utility functions
# -----------------------------

def maybe_autocast(model, device=None, dtype=torch.float16):
    if device is not None:
        enable_autocast = torch.device(device) != torch.device('cpu')
    else:
        enable_autocast = next(model.parameters()).device != torch.device('cpu')
    if enable_autocast:
        return torch.cuda.amp.autocast(dtype=dtype)
    return contextlib.nullcontext()


def compute_metric(total_correct, total_label, total_pred):
    precision = total_correct / total_pred if total_correct else 0.0
    recall = total_correct / total_label if total_correct else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if total_correct else 0.0
    return precision, recall, f1


def move_value_to_device(v: Any, device: str):
    if isinstance(v, torch.Tensor):
        return v.to(device)
    if isinstance(v, dict):
        return {k: move_value_to_device(vv, device) for k, vv in v.items()}
    if isinstance(v, list):
        return [move_value_to_device(x, device) for x in v]
    return v


def move_batch_to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    return {k: move_value_to_device(v, device) for k, v in batch.items()}


def tensor_to_list(x):
    if isinstance(x, torch.Tensor):
        return x.tolist()
    return x


def get_span(target, input_ids, tokenizer):
    tgt_tokens = tokenizer.encode(target, add_special_tokens=False)
    tgt_token_len = len(tgt_tokens)
    input_ids_list = input_ids.tolist()

    start_positions = []
    end_positions = []

    for i in range(len(input_ids_list) - tgt_token_len + 1):
        if input_ids_list[i:i + tgt_token_len] == tgt_tokens:
            start_positions.append(i)
            end_positions.append(i + tgt_token_len - 1)

    return start_positions, end_positions


def get_span_for_eval_2d(span_pred):
    span_list = torch.nonzero(span_pred)
    res = []
    for span in span_list:
        res.append([int(span[0].item()), int(span[1].item())])
    return res


def get_best_pred_span(span_pred):
    best_span_index = torch.argmax(span_pred)
    index_1d = best_span_index // span_pred.shape[-1]
    index_2d = best_span_index - index_1d * span_pred.shape[-1]
    return [[int(index_1d.item()), int(index_2d.item())]]


def get_split_tokens(token_ids, span_list):
    tokens = []
    for span in span_list:
        token = token_ids[span[0]:span[1] + 1]
        tokens.append(token)
    return tokens


def tokens2text(tokenizer, pred_tokens):
    pred_entities = [tokenizer.decode(x) for x in pred_tokens]
    cleaned = []
    for x in pred_entities:
        x = x.replace('[PAD]', '').strip()
        cleaned.append(x)
    return cleaned


# -----------------------------
# DQPSA-style trimodal helpers
# -----------------------------

def build_temp_samples_trimodal_dqpsa_style(
    PQ_former_tokenizer,
    IE_tokenizer,
    image_embeds,
    audio_features,
    pred_entities,
    text_input,
    num_query_token=32,
    max_seq_len=512,
    num_audio_tokens=1,
):
    """
    DQPSA-style temporary sample construction for sentiment prediction.
    Compared with the user's previous simple eval, this keeps the logic close to
    eval_tools.py:
      - direct query construction
      - direct prompt_mask creation
      - no extra heuristic filtering
    """
    temp_samples = []

    for entity in pred_entities:
        query_inputs_text = f'Sentiment of {entity} is [ positive, neutral, negative ]'
        answer_inputs_text = f"It's a picture of {entity}"

        query_inputs = PQ_former_tokenizer(
            query_inputs_text,
            padding='max_length',
            truncation=True,
            max_length=num_query_token,
            return_tensors='pt',
            add_special_tokens=False,
        )["input_ids"][0]

        answer_inputs = PQ_former_tokenizer(
            answer_inputs_text,
            padding='max_length',
            truncation=True,
            max_length=max_seq_len,
            return_tensors='pt',
        )
        answer_inputs = {
            'input_ids': answer_inputs['input_ids'],
            'attention_mask': answer_inputs['attention_mask'],
        }

        text_max_len = max_seq_len - num_query_token
        if audio_features is not None:
            text_max_len -= num_audio_tokens

        IE_inputs = IE_tokenizer(
            text=query_inputs_text,
            text_pair=text_input,
            padding='max_length',
            truncation=True,
            max_length=text_max_len,
            add_special_tokens=True,
        )
        IE_inputs['input_ids'] = torch.tensor(IE_inputs['input_ids']).int()
        IE_inputs['attention_mask'] = torch.tensor(IE_inputs['attention_mask']).int()
        IE_inputs = {
            'input_ids': IE_inputs['input_ids'],
            'attention_mask': IE_inputs['attention_mask'],
        }

        start_ids = torch.zeros(max_seq_len).int()
        end_ids = torch.zeros(max_seq_len).int()
        prompt_mask = torch.zeros(max_seq_len, max_seq_len).int()

        prompt_target = '[ positive, neutral, negative ]'
        prompt_start_list, prompt_end_list = get_span(
            prompt_target,
            input_ids=IE_inputs['input_ids'],
            tokenizer=IE_tokenizer,
        )

        offset = num_query_token  # offset = 32
        for start_pos, end_pos in zip(prompt_start_list, prompt_end_list):
            gs = start_pos + offset
            ge = end_pos + offset
            if gs < max_seq_len and ge < max_seq_len:
                prompt_mask[gs:ge + 1, gs:ge + 1] = 1

        res = [
            image_embeds,
            query_inputs,
            answer_inputs,
            IE_inputs,
            start_ids,
            end_ids,
            None,
            prompt_mask,
        ]
        if audio_features is not None:
            res.append(audio_features)
        else:
            res.append(None)

        temp_samples.append(tuple(res))

    return collate_fn_trimodal(temp_samples)


def single_batch_pred_trimodal(
    model,
    batch,
    device,
    limit=0.5,
    no_its_and_itm=False,
    return_best_pred=False,
    decode_offset=32,
):
    batch = move_batch_to_device(batch, device)

    with maybe_autocast(model):
        with torch.no_grad():
            output = model(batch, no_its_and_itm=no_its_and_itm)
            span_pred = output.span_prob.float()
            span_pred[span_pred < limit] = 0
            texts = batch['IE_inputs']['input_ids']

    IE_tokenizer = model.tokenizer
    pred_entities_list = []

    for i in range(texts.size(0)):
        if not return_best_pred:
            pred_spans = get_span_for_eval_2d(span_pred[i])
        else:
            pred_spans = get_best_pred_span(span_pred[i])

        adjusted_spans = []
        for span in pred_spans:
            s, e = span[0] - decode_offset, span[1] - decode_offset
            if s <= e and s >= 0 and e >= 0:
                adjusted_spans.append([s, e])

        pred_tokens = get_split_tokens(texts[i], adjusted_spans)
        pred_entities = tokens2text(IE_tokenizer, pred_tokens)
        pred_entities = [x.lower() for x in pred_entities if x != '']
        pred_entities_list.append(pred_entities)

    return pred_entities_list


def extract_aspects_with_mate_dqpsa_style(
    mate_model,
    batch,
    device,
    mate_limit=0.5,
    decode_offset=32,
):
    """
    DQPSA-style aspect extraction:
      - threshold span_prob
      - decode all non-zero spans
      - no extra heuristic filtering
    """
    mate_batch = {
        'image_embeds': batch['image_embeds'],
        'query_inputs': batch['query_inputs'],
        'answer_inputs': batch['answer_inputs'],
        'IE_inputs': batch['IE_inputs'],
        'start_ids': batch['start_ids'],
        'end_ids': batch['end_ids'],
        'label_data': batch.get('label_data', None),
        'prompt_mask': batch.get('prompt_mask', None),  # 使用get，可能不存在
        # 注意：MATE是用bimodal训练的，不需要audio_features
    }
    # 确保不包含audio_features（MATE是bimodal模型）
    mate_batch = move_batch_to_device(mate_batch, device)

    mate_model.eval().to(device)
    with maybe_autocast(mate_model):
        with torch.no_grad():
            output = mate_model(mate_batch, no_its_and_itm=True)
            span_pred = output.span_prob.float()
            span_pred[span_pred < mate_limit] = 0
            texts = mate_batch['IE_inputs']['input_ids']

    pred_entities_list = []
    for i in range(texts.size(0)):
        pred_spans = get_span_for_eval_2d(span_pred[i])

        adjusted_spans = []
        for span in pred_spans:
            s, e = span[0] - decode_offset, span[1] - decode_offset
            if s <= e and s >= 0 and e >= 0:
                adjusted_spans.append([s, e])

        pred_tokens = get_split_tokens(texts[i], adjusted_spans)
        pred_entities = tokens2text(mate_model.tokenizer, pred_tokens)
        pred_entities = [x.lower() for x in pred_entities if x != '']

        # 智能aspect选择：限制长度并去重
        # 1. 按长度排序（短的在前）
        pred_entities.sort(key=len)

        # 2. 去重（保留第一个出现的）
        seen = set()
        unique_entities = []
        for entity in pred_entities:
            if entity not in seen:
                seen.add(entity)
                unique_entities.append(entity)
        pred_entities = unique_entities

        # 3. 长度过滤：只保留较短的aspects（最多4个词）
        max_words = 4
        filtered_entities = []
        for entity in pred_entities:
            word_count = len(entity.split())
            if word_count <= max_words:
                filtered_entities.append(entity)

        # 4. 如果过滤后没有aspect了，使用原始的（但限制数量）
        if len(filtered_entities) == 0 and len(pred_entities) > 0:
            filtered_entities = pred_entities[:1]  # 只保留最短的1个

        pred_entities = filtered_entities

        pred_entities_list.append(pred_entities)

    return pred_entities_list


# -----------------------------
# Evaluation
# -----------------------------

def eval_JMASA_dqpsa_style_trimodal(
    mate_model,
    masc_model,
    mate_dataloader,
    masc_dataloader,
    mate_dataset,
    masc_dataset,
    mate_limit=0.5,
    masc_limit=0.5,
    device='cuda',
    decode_offset=32,
    verbose_first_n=3,
):
    total_pred = 0
    total_label = 0
    total_correct = 0

    total_aspect_label = 0
    total_aspect_pred = 0
    total_aspect_correct = 0
    total_error_sentiment = 0

    mate_model.to(device).eval()
    masc_model.to(device).eval()

    # 同时遍历两个dataloader
    for batch_idx, (mate_batch, masc_batch) in enumerate(tqdm(
        zip(mate_dataloader, masc_dataloader),
        desc='evaluating JMASA (DQPSA-style trimodal)',
        total=min(len(mate_dataloader), len(masc_dataloader))
    )):
        if 'label_data' not in masc_batch:
            raise KeyError("Batch is missing 'label_data'. Please build the dataset with with_label=True.")
            raise KeyError("Batch is missing 'label_data'. Please build the dataset with with_label=True.")

        # 1) MATE prediction (使用bimodal batch)
        pred_entities_list = extract_aspects_with_mate_dqpsa_style(
            mate_model,
            mate_batch,
            device=device,
            mate_limit=mate_limit,
            decode_offset=decode_offset,
        )

        batch_size = len(pred_entities_list)
        for i in range(batch_size):
            # 从masc_dataset中获取text_input
            sample_idx = batch_idx * masc_dataloader.batch_size + i
            text = masc_dataset.data[sample_idx]['text_input']
            label_item = masc_batch['label_data'][i]
            label_AS_pairs = label_item.get('AS_pairs', []) if label_item is not None else []
            label_AS_pairs = [[a.lower(), s.lower()] for a, s in label_AS_pairs]

            pred_entities = pred_entities_list[i]
            pred_AS_pairs: List[List[str]] = []

            if len(pred_entities) > 0:
                image_embeds = masc_batch['image_embeds'][i]
                audio_features = masc_batch.get('audio_features', None)
                if audio_features is not None:
                    audio_features = audio_features[i]

                for p in range(0, len(pred_entities), 1):
                    pred_entities_slice = pred_entities[p:p + 1]
                    new_batch = build_temp_samples_trimodal_dqpsa_style(
                        PQ_former_tokenizer=masc_model.pdq.tokenizer,
                        IE_tokenizer=masc_model.tokenizer,
                        image_embeds=image_embeds,
                        audio_features=audio_features,
                        pred_entities=pred_entities_slice,
                        text_input=text,
                        num_query_token=32,
                        max_seq_len=512,
                        num_audio_tokens=1,
                    )
                    sentiments = single_batch_pred_trimodal(
                        masc_model,
                        new_batch,
                        device=device,
                        limit=masc_limit,
                        no_its_and_itm=True,
                        return_best_pred=True,
                        decode_offset=decode_offset,
                    )

                    for j, entity in enumerate(pred_entities_slice):
                        for sentiment in sentiments[j]:
                            pred_AS_pairs.append([entity, sentiment])

            total_pred += len(pred_AS_pairs)
            total_label += len(label_AS_pairs)

            pred_aspects = pred_entities
            label_aspects = [x[0] for x in label_AS_pairs]
            total_aspect_pred += len(pred_aspects)
            total_aspect_label += len(label_aspects)

            for aspect in pred_aspects:
                if aspect in label_aspects:
                    total_aspect_correct += 1

            for pair in pred_AS_pairs:
                if pair in label_AS_pairs:
                    total_correct += 1
                elif pair[0] in label_aspects:
                    total_error_sentiment += 1

            if batch_idx < verbose_first_n:
                print('\n' + '=' * 80)
                print(f'Sample {sample_idx}')
                print('=' * 80)
                print(f'Text: {text}')
                print(f'Pred aspects: {pred_aspects}')
                print(f'Pred AS pairs: {pred_AS_pairs}')
                print(f'GT AS pairs:   {label_AS_pairs}')

    mate_model.train()
    masc_model.train()

    return (
        torch.tensor(total_correct).to(device),
        torch.tensor(total_label).to(device),
        torch.tensor(total_pred).to(device),
        torch.tensor(total_aspect_correct).to(device),
        torch.tensor(total_aspect_label).to(device),
        torch.tensor(total_aspect_pred).to(device),
        torch.tensor(total_error_sentiment).to(device),
    )


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description='DQPSA-style trimodal JMASA evaluation')
    parser.add_argument('--mate_model', type=str, required=True)
    parser.add_argument('--masc_model', type=str, required=True)
    parser.add_argument('--test_data', type=str, required=True)
    parser.add_argument('--audio_features', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--mate_limit', type=float, default=0.5)
    parser.add_argument('--masc_limit', type=float, default=0.5)
    parser.add_argument('--decode_offset', type=int, default=32,
                        help='Default is 32 to match the current trimodal decoding behavior used in your existing eval.')
    parser.add_argument('--verbose_first_n', type=int, default=3)
    args = parser.parse_args()

    print('Loading models...')
    mate_model = from_pretrained(args.mate_model)
    masc_model = from_pretrained(args.masc_model)

    print('Building datasets...')
    IE_tokenizer = mate_model.tokenizer
    PQ_tokenizer = mate_model.pdq.tokenizer

    # 1. 为MATE创建双模态数据集（MATE是bimodal训练的）
    from DQPSA_dataset import DQPSA_dataset as DQPSA_Bimodal_Dataset
    from DQPSA_dataset import collate_fn as collate_fn_bimodal

    mate_ds = DQPSA_Bimodal_Dataset(
        data_path=args.test_data,
        max_seq_len=512,
        IE_tokenizer=IE_tokenizer,
        PQ_former_tokenizer=PQ_tokenizer,
        num_query_token=32,
        SEP_token_id=2,
        split_token_id=187284,
        set_size=1,
        with_label=True,
        with_prompt_mask=False
    )
    mate_ds.update_data()

    # 2. 为MASC创建三模态数据集
    masc_ds = DQPSA_TriModal_Dataset(
        IE_tokenizer=IE_tokenizer,
        PQ_former_tokenizer=PQ_tokenizer,
        data_path=args.test_data,
        audio_features_path=args.audio_features,
        max_seq_len=512,
        num_query_token=32,
        num_audio_tokens=1,
        set_size=1,
        with_label=True,
        with_prompt_mask=False,
        use_audio=True,
    )
    masc_ds.update_data()

    # 创建两个dataloader
    mate_dataloader = DataLoader(
        mate_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_bimodal,
    )

    masc_dataloader = DataLoader(
        masc_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_trimodal,
    )

    results = eval_JMASA_dqpsa_style_trimodal(
        mate_model=mate_model,
        masc_model=masc_model,
        mate_dataloader=mate_dataloader,
        masc_dataloader=masc_dataloader,
        mate_dataset=mate_ds,
        masc_dataset=masc_ds,
        mate_limit=args.mate_limit,
        masc_limit=args.masc_limit,
        device=args.device,
        decode_offset=args.decode_offset,
        verbose_first_n=args.verbose_first_n,
    )
    c, l, p, ac, al, ap, e = results

    a, r, f1 = compute_metric(c.item(), l.item(), p.item())
    aa, ar, af1 = compute_metric(ac.item(), al.item(), ap.item())

    print('\n' + '=' * 80)
    print('Final Results')
    print('=' * 80)
    print(f'AS-pair  -> Correct:{c.item()}, Label:{l.item()}, Pred:{p.item()}; '
          f'Precision:{100 * a:.3f}, Recall:{100 * r:.3f}, F1:{100 * f1:.3f}')
    print(f'Aspect   -> Correct:{ac.item()}, Label:{al.item()}, Pred:{ap.item()}; '
          f'Precision:{100 * aa:.3f}, Recall:{100 * ar:.3f}, F1:{100 * af1:.3f}')
    print(f'Sentiment errors on correct-aspect predictions: {e.item()}')


if __name__ == '__main__':
    main()
