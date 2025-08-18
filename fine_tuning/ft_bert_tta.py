import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import (AlbertTokenizerFast, BertConfig, BertModel,
                          TrainerCallback, BertPreTrainedModel,
                          DataCollatorWithPadding, TrainingArguments, Trainer,
                          EvalPrediction)
from transformers.trainer import EvalLoopOutput
import os
import json
from collections import defaultdict
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from safetensors.torch import load_file
import csv
import time


def prepare_tokenizer(spm_model_path: str, model_max_length: int = 512):
    tokenizer = AlbertTokenizerFast(
        vocab_file=spm_model_path,
        do_lower_case=False,
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    special_tokens = {
        'cls_token': '[FLOW_START]',
        'sep_token': '[FLOW_END]',
        'additional_special_tokens': ['[PACKET_START]', '[PACKET_END]']
    }
    tokenizer.add_special_tokens(special_tokens)
    return tokenizer


def encode_flow(flow: str,
                tokenizer,
                max_seq_len=512,
                stride=256,
                max_packet_segments=4096,
                max_chunks=None):
    packets = flow.split('\n')
    tokens = [tokenizer.cls_token]
    seg_ids = [0]
    for pkt_idx, pkt in enumerate(packets):
        seg_id = min(pkt_idx, max_packet_segments - 1)
        tokens.append('[PACKET_START]')
        seg_ids.append(seg_id)
        pkt_tokens = tokenizer.tokenize(pkt)
        tokens.extend(pkt_tokens)
        seg_ids.extend([seg_id] * len(pkt_tokens))
        tokens.append('[PACKET_END]')
        seg_ids.append(seg_id)
    end_seg = min(len(packets), max_packet_segments - 1)
    tokens.append(tokenizer.sep_token)
    seg_ids.append(end_seg)
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    attention_mask = [1] * len(input_ids)
    samples = []

    n_chunks = 0
    for start in range(0, len(input_ids), stride):
        if max_chunks is not None and n_chunks >= max_chunks:
            break
        chunk_ids = input_ids[start:start + max_seq_len]
        chunk_mask = attention_mask[start:start + max_seq_len]
        chunk_types = seg_ids[start:start + max_seq_len]
        pad_len = max_seq_len - len(chunk_ids)
        if pad_len > 0:
            chunk_ids += [tokenizer.pad_token_id] * pad_len
            chunk_mask += [0] * pad_len
            chunk_types += [0] * pad_len
        samples.append({
            'input_ids': chunk_ids,
            'attention_mask': chunk_mask,
            'token_type_ids': np.array(chunk_types, dtype=np.int16),
        })
        n_chunks += 1
    return samples


def collect_flow_files_from_dir(folder_path):
    flow_path_label_list = []
    txt_files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith('.txt')])
    for label_id, fname in enumerate(txt_files):
        path = os.path.join(folder_path, fname)
        flow_path_label_list.append((path, label_id))
    return flow_path_label_list


def load_flows(path, label, max_packets=1200):
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read().strip()
    flows = [x for x in raw.split('\n\n') if x.strip()]
    result = []
    for f in flows:
        packets = f.split('\n')
        if max_packets is not None:
            packets = packets[:max_packets]
        new_flow = '\n'.join(packets)
        result.append({'flow': new_flow, 'label': label})
    return result


def build_datasets_multilabel(flow_path_label_list,
                              tokenizer,
                              max_len=512,
                              stride=256,
                              max_segs=4096,
                              num_proc=1,
                              max_chunks=512):
    # 1. Load and flatten all flows with label
    all_data = []
    for path, label in flow_path_label_list:
        all_data.extend(load_flows(path, label))

    train_flows = all_data

    def chunk_map(batch):
        batch_out = {
            'input_ids': [],
            'attention_mask': [],
            'token_type_ids': [],
            'label': [],
            'flow_id': []
        }
        for flow, label, fid in zip(batch['flow'], batch['label'],
                                    batch['flow_id']):
            chunks = encode_flow(flow=flow,
                                 tokenizer=tokenizer,
                                 max_seq_len=max_len,
                                 stride=stride,
                                 max_packet_segments=max_segs,
                                 max_chunks=max_chunks)
            # Limit the number of chunks per flow
            chunks = chunks[:max_chunks]
            batch_out['input_ids'].append([c['input_ids'] for c in chunks])
            batch_out['attention_mask'].append(
                [c['attention_mask'] for c in chunks])
            batch_out['token_type_ids'].append(
                [c['token_type_ids'] for c in chunks])
            batch_out['label'].append(label)
            batch_out['flow_id'].append(fid)

        return batch_out

    train_raw = Dataset.from_list([{
        **ex, 'flow_id': i
    } for i, ex in enumerate(train_flows)])

    train_dataset = train_raw.map(chunk_map,
                                  batched=True,
                                  num_proc=num_proc,
                                  remove_columns=['flow'],
                                  desc="Encoding train flows")

    return train_dataset


class FlowBertClassifier(nn.Module):

    def __init__(self, bert_path, num_labels=2, pooling='attention'):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_path)
        self.pooling = pooling
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        if pooling == 'attention':
            self.attn = nn.Sequential(
                nn.Linear(self.bert.config.hidden_size, 128), nn.Tanh(),
                nn.Linear(128, 1))

    def forward(self,
                input_ids,
                attention_mask,
                token_type_ids,
                chunk_mask,
                labels=None,
                flow_id=None):
        B, N, L = input_ids.shape
        input_ids = input_ids.view(B * N, L)
        attention_mask = attention_mask.view(B * N, L)
        token_type_ids = token_type_ids.view(B * N, L)
        outputs = self.bert(input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids)
        cls = outputs.last_hidden_state[:, 0]  # [B*N, hidden]
        cls = cls.view(B, N, -1)  # [B, N, hidden]
        # Pooling
        if self.pooling == 'mean':
            chunk_mask_ = chunk_mask.unsqueeze(-1)  # [B, N, 1]
            summed = (cls * chunk_mask_).sum(dim=1)
            count = chunk_mask_.sum(dim=1).clamp(min=1)
            pooled = summed / count
        elif self.pooling == 'attention':
            attn_score = self.attn(cls).squeeze(-1)  # [B, N]
            attn_score = attn_score.masked_fill(chunk_mask == 0, float('-inf'))
            attn_weight = torch.softmax(attn_score, dim=1)
            pooled = (attn_weight.unsqueeze(-1) * cls).sum(
                dim=1)  # [B, hidden]
        else:
            raise NotImplementedError
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return {'loss': loss, 'logits': logits, 'flow_id': flow_id}


class FlowTrainer(Trainer):

    def prediction_step(self,
                        model,
                        inputs,
                        prediction_loss_only=False,
                        ignore_keys=None):
        model.eval()
        with torch.no_grad():
            out = model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                token_type_ids=inputs['token_type_ids'],
                chunk_mask=inputs['chunk_mask'],
                labels=inputs.get('labels', None),
                flow_id=inputs.get('flow_id', None),
            )
        loss = out['loss']
        logits = out['logits']
        labels = inputs.get('labels', None)
        return (loss, logits.detach().cpu(),
                labels.detach().cpu() if labels is not None else None)


def compute_metrics(eval_preds):
    preds = np.argmax(eval_preds.predictions, axis=1)
    labels = eval_preds.label_ids
    report = classification_report(labels,
                                   preds,
                                   output_dict=True,
                                   zero_division=0)

    def safe_get(metric_dict, key):
        val = metric_dict.get(key, 0.0)
        return float(val) if val == val else 0.0

    return {
        "eval_flow_accuracy": safe_get(report, "accuracy"),
        "eval_flow_macro_f1": safe_get(report["macro avg"], "f1-score"),
        "eval_flow_weighted_f1": safe_get(report["weighted avg"], "f1-score"),
        "eval_flow_precision": safe_get(report["weighted avg"], "precision"),
        "eval_flow_recall": safe_get(report["weighted avg"], "recall")
    }


def create_data_collator(tokenizer):

    def data_collator(batch):
        # batch: List[dict], each dict contains fields as above
        max_chunks = max(len(x['input_ids']) for x in batch)
        seq_len = len(batch[0]['input_ids'][0])

        def pad_chunks(arr, pad_val):
            arr = [np.array(a) for a in arr]
            arr = arr + [np.full(seq_len, pad_val)] * (max_chunks - len(arr))
            return np.stack(arr)

        input_ids = np.stack([
            pad_chunks(x['input_ids'], tokenizer.pad_token_id) for x in batch
        ])  # [B, N, L]
        attention_mask = np.stack(
            [pad_chunks(x['attention_mask'], 0) for x in batch])
        token_type_ids = np.stack(
            [pad_chunks(x['token_type_ids'], 0) for x in batch])

        # chunk_mask: [B, N], 1=real chunk, 0=pad chunk
        chunk_mask = np.stack([
            np.array([1] * len(x['input_ids']) + [0] *
                     (max_chunks - len(x['input_ids']))) for x in batch
        ])  # [B, N]

        batch_dict = {
            'input_ids': torch.tensor(input_ids),
            'attention_mask': torch.tensor(attention_mask),
            'token_type_ids': torch.tensor(token_type_ids),
            'chunk_mask': torch.tensor(chunk_mask),
            'labels': torch.tensor([x['label'] for x in batch]),
            'flow_id': torch.tensor([x['flow_id'] for x in batch])
        }
        return batch_dict

    return data_collator


class TrainEfficiencyCallback(TrainerCallback):

    def __init__(self, output_path="tta_metrics.csv", tracked_metrics=None):
        self.output_path = output_path
        self.tracked_metrics = tracked_metrics or ["eval_accuracy"]
        self.start_time = None

        # Create CSV file and write header
        with open(self.output_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "elapsed_time"] + self.tracked_metrics)

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        elapsed = time.time() - self.start_time
        step = state.global_step
        row = [step, round(elapsed, 2)]
        for key in self.tracked_metrics:
            row.append(round(metrics.get(key, -1),
                             4))  # fallback -1 if missing

        with open(self.output_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)


def main():

    train_path = './vpn_service_train_words'
    test_path = './vpn_service_eval_words'
    output_dir = './bert_vpn_service'
    model_path = './checkpoint-140000'
    fine_tune_path = './bert_vpn_service/checkpoint-1060/model.safetensors'
    os.makedirs(output_dir, exist_ok=True)

    def reset_all_weights(model):
        for module in model.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()

    tokenizer = AlbertTokenizerFast.from_pretrained(model_path)

    label_list_train = collect_flow_files_from_dir(train_path)
    train_ds = build_datasets_multilabel(label_list_train,
                                         tokenizer,
                                         max_chunks=84)
    label_list_test = collect_flow_files_from_dir(test_path)
    test_ds = build_datasets_multilabel(label_list_test,
                                        tokenizer,
                                        max_chunks=84)

    model = FlowBertClassifier(model_path,
                               num_labels=len(label_list_train),
                               pooling='attention')
    # state_dict = load_file(fine_tune_path)
    # model.load_state_dict(state_dict)
    #reset_all_weights(model)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        per_device_eval_batch_size=1,
        eval_strategy="steps",
        save_strategy="epoch",
        dataloader_num_workers=1,
        fp16=True,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        num_train_epochs=5,
        logging_steps=100,
        eval_steps=50,
        save_total_limit=1,
        #load_best_model_at_end=True,
        #metric_for_best_model="eval_flow_macro_f1",
        #greater_is_better=True)
    )

    trainer = FlowTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
        data_collator=create_data_collator(tokenizer),
        callbacks=[
            TrainEfficiencyCallback(
                output_path="tta_metrics.csv",
                tracked_metrics=["eval_flow_accuracy", "eval_flow_macro_f1"])
        ]
        #callbacks=[TrainMetricsCallback("train_metrics.json")]
    )

    trainer.train()

    label_list_test = collect_flow_files_from_dir(test_path)
    test_ds = build_datasets_multilabel(label_list_test,
                                        tokenizer,
                                        max_chunks=84)
    predictions = trainer.predict(test_ds)
    print(predictions.metrics)

    y_pred = np.argmax(predictions.predictions, axis=1)
    y_true = predictions.label_ids
    np.savez('vpn_service_bert_predictions.npz', y_true=y_true, y_pred=y_pred)


if __name__ == "__main__":
    main()
