import os
import json
from datasets import Dataset, concatenate_datasets
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import math
from mamba_ssm import Mamba2
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import pandas as pd
import time


def encode_flow_mamba(byte_seq,
                      pkt_lens,
                      max_len,
                      stride,
                      stride_size=8,
                      max_pkt_id=4096,
                      max_global_pos=40960,
                      max_chunks=None):
    pkt_ids = []
    for i, l in enumerate(pkt_lens):
        pkt_ids.extend([min(i, max_pkt_id - 1)] * l)

    total_len = len(byte_seq)
    start_positions = list(range(0, total_len, stride))
    if start_positions and start_positions[-1] + max_len > total_len:
        start_positions = start_positions[:-1]
    start_positions.append(max(0, total_len - max_len))

    samples = []
    for idx, start in enumerate(start_positions):
        if max_chunks is not None and idx >= max_chunks:
            break
        chunk = byte_seq[start:start + max_len]
        pad_len = max_len - len(chunk)
        chunk += [0] * pad_len

        global_ids = [
            min(start + i, max_global_pos - 1)
            for i in range(0, max_len, stride_size)
        ]
        pkt_ids_chunk = [
            pkt_ids[i] if i < len(pkt_ids) else 0
            for i in range(start, start + max_len)
        ]
        packet_ids = pkt_ids_chunk[::stride_size]

        samples.append({
            "input": chunk,  # [max_len]
            "global_ids": global_ids,  # [n_patches]
            "packet_ids": packet_ids  # [n_patches]
        })
    return samples


def build_flowmamba_classification_dataset(data_dir,
                                           max_len=1600,
                                           stride=800,
                                           stride_size=8,
                                           max_chunks=768,
                                           num_proc=1):
    jsonl_files = [f for f in os.listdir(data_dir) if f.endswith(".jsonl")]
    jsonl_paths = [os.path.join(data_dir, f) for f in jsonl_files]
    class_names = [os.path.splitext(f)[0] for f in jsonl_files]
    label2id = {name: i for i, name in enumerate(sorted(class_names))}
    print("Label mapping:", label2id)

    def load_one_dataset(path, label_id, max_total_len=614400):
        byte_seq_list, pkt_lens_list, label_list = [], [], []
        with open(path, 'r') as f:
            for line in tqdm(f, desc=f"Loading {os.path.basename(path)}"):
                obj = json.loads(line)
                pkt_lens = obj["pkt_lens"]
                byte_seq = obj["byte_seq"]

                total = 0
                n_pkts = 0
                for l in pkt_lens:
                    total += l
                    n_pkts += 1
                    if total > max_total_len:
                        break

                pkt_lens_trunc = pkt_lens[:n_pkts]
                trunc_total = sum(pkt_lens_trunc)
                byte_seq_trunc = byte_seq[:trunc_total]

                byte_seq_list.append(byte_seq_trunc)
                pkt_lens_list.append(pkt_lens_trunc)
                label_list.append(label_id)
        return Dataset.from_dict({
            "byte_seq": byte_seq_list,
            "pkt_lens": pkt_lens_list,
            "label": label_list
        })

    print("[1/3] Loading all files...")
    all_datasets = []
    for path in jsonl_paths:
        class_name = os.path.splitext(os.path.basename(path))[0]
        label_id = label2id[class_name]
        all_datasets.append(load_one_dataset(path, label_id))

    print("[2/3] Concatenating datasets...")
    combined = concatenate_datasets(all_datasets)

    def tokenize_fn(examples):
        input_chunks, global_id_chunks, packet_id_chunks, label_chunks, fid_chunks = [], [], [], [], []
        for flow_id, (byte_seq, pkt_lens, label) in enumerate(
                tqdm(zip(examples["byte_seq"], examples["pkt_lens"],
                         examples["label"]),
                     total=len(examples["byte_seq"]),
                     desc="Encoding flows")):
            chunks = encode_flow_mamba(byte_seq, pkt_lens, max_len, stride,
                                       stride_size)
            if len(chunks) > max_chunks:
                chunks = chunks[:max_chunks]
            input_chunks.append([c["input"] for c in chunks])  # [N, max_len]
            global_id_chunks.append([c["global_ids"]
                                     for c in chunks])  # [N, n_patches]
            packet_id_chunks.append([c["packet_ids"]
                                     for c in chunks])  # [N, n_patches]
            label_chunks.append(label)
            fid_chunks.append(flow_id)
        return {
            "input": input_chunks,  # [N, max_len]
            "global_ids": global_id_chunks,  # [N, n_patches]
            "packet_ids": packet_id_chunks,  # [N, n_patches]
            "label": label_chunks,
            "flow_id": fid_chunks
        }

    print("[3/3] Tokenizing with sliding window...")
    tokenized = combined.map(tokenize_fn,
                             batched=True,
                             num_proc=num_proc,
                             remove_columns=["byte_seq", "pkt_lens"],
                             load_from_cache_file=False,
                             desc="Tokenizing flows")
    return tokenized.with_format("torch"), label2id


class MambaEncoder(nn.Module):

    def __init__(self, dim=256, expand=2, dropout=0.1):
        super().__init__()
        self.mamba = Mamba2(
            d_model=dim,
            d_state=16,
            expand=expand,
            d_conv=4,
            bias=True,
            conv_bias=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.mamba(x)) + x


class FlowMambaEncoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.patch_size = config.stride_size
        self.encoder_dim = config.encoder_dim

        self.patch_embed = nn.Conv1d(1,
                                     config.encoder_dim,
                                     kernel_size=self.patch_size,
                                     stride=self.patch_size)
        self.encoder_blocks = nn.Sequential(*[
            MambaEncoder(config.encoder_dim, config.encoder_expand,
                         config.dropout)
            for _ in range(config.num_encoder_layers)
        ])

        self.global_pos_embed = nn.Parameter(
            torch.zeros(config.max_global_pos, config.encoder_dim))
        self.packet_embed = nn.Embedding(config.max_packet_id + 1,
                                         config.encoder_dim)
        self.encoder_pos_embed = nn.Parameter(
            torch.zeros(1, config.max_patch_per_chunk, config.encoder_dim))

        nn.init.trunc_normal_(self.global_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.encoder_pos_embed, std=0.02)

    def forward(self, x, global_ids, packet_ids):
        x = x.float()
        x = self.patch_embed(x.unsqueeze(1)).transpose(1, 2)  # (B, L, D)
        B, L, D = x.shape
        x = x + self.encoder_pos_embed[:, :L, :] + self.global_pos_embed[
            global_ids] + self.packet_embed(packet_ids)
        x_encoded = self.encoder_blocks(x)
        return x_encoded


class FlowMambaClassifier(nn.Module):

    def __init__(self, config, num_classes, pooling='attention'):
        super().__init__()
        self.encoder = FlowMambaEncoder(config)  # 你的 encoder
        self.pooling = pooling
        if pooling == 'attention':
            self.attn = nn.Sequential(nn.Linear(config.encoder_dim, 128),
                                      nn.Tanh(), nn.Linear(128, 1))
        self.cls_head = nn.Linear(config.encoder_dim, num_classes)

    def forward(self, x, gid, pid, chunk_mask, labels=None):
        # x: [B, N, max_len]; gid/pid: [B, N, n_patches]; chunk_mask: [B, N]
        B, N, L = x.shape
        n_patches = gid.shape[-1]
        x = x.view(B * N, L)
        gid = gid.view(B * N, n_patches)
        pid = pid.view(B * N, n_patches)
        patch_emb = self.encoder(x, gid, pid)  # [B*N, n_patches, D]
        chunk_repr = patch_emb[:, -1, :]  # [B*N, D]
        chunk_repr = chunk_repr.view(B, N, -1)  # [B, N, D]
        if self.pooling == 'mean':
            mask = chunk_mask.unsqueeze(-1)
            pooled = (chunk_repr * mask).sum(1) / mask.sum(1).clamp(min=1)
        elif self.pooling == 'attention':
            attn_score = self.attn(chunk_repr).squeeze(-1)
            attn_score = attn_score.masked_fill(chunk_mask == 0, float('-inf'))
            attn_weight = torch.softmax(attn_score, dim=1)
            pooled = (attn_weight.unsqueeze(-1) * chunk_repr).sum(1)
        else:
            raise NotImplementedError
        logits = self.cls_head(pooled)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return {'loss': loss, 'logits': logits}


def flow_collate_fn(batch, max_len=1600, n_patches=200, pad_val=0):
    batch_size = len(batch)
    max_nchunk = max(len(x['input']) for x in batch)

    def pad_chunks(arr, pad_val, chunk_len):
        arr = [np.array(a[:chunk_len]) for a in arr[:max_nchunk]]
        arr += [np.zeros(
            (chunk_len, ), dtype=np.int64)] * (max_nchunk - len(arr))
        arr = [
            a if len(a) == chunk_len else np.pad(a, (0, chunk_len - len(a)),
                                                 constant_values=pad_val)
            for a in arr
        ]
        return np.stack(arr)

    inputs, global_ids, packet_ids, labels = [], [], [], []
    chunk_mask = np.zeros((batch_size, max_nchunk), dtype=np.float32)
    for i, x in enumerate(batch):
        inputs.append(pad_chunks(x['input'], pad_val, max_len))  # [N, max_len]
        global_ids.append(pad_chunks(x['global_ids'], pad_val,
                                     n_patches))  # [N, n_patches]
        packet_ids.append(pad_chunks(x['packet_ids'], pad_val,
                                     n_patches))  # [N, n_patches]
        labels.append(x['label'])
        chunk_mask[i, :min(len(x['input']), max_nchunk)] = 1

    inputs = np.array(inputs)
    global_ids = np.array(global_ids)
    packet_ids = np.array(packet_ids)
    labels = np.array(labels)
    return {
        "input": torch.tensor(inputs, dtype=torch.long),
        "global_ids": torch.tensor(global_ids, dtype=torch.long),
        "packet_ids": torch.tensor(packet_ids, dtype=torch.long),
        "chunk_mask": torch.tensor(chunk_mask),
        "label": torch.tensor(labels, dtype=torch.long)
    }


def train_classifier(model,
                     dataloader,
                     test_dataloader,
                     optimizer,
                     device,
                     num_epochs=5,
                     scheduler=None,
                     accum_steps=1):
    model.to(device)
    start_time = time.time()
    tta_records = []
    for epoch in range(1, num_epochs + 1):
        elapsed_time = time.time() - start_time
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        print(f"\n=== Epoch {epoch}/{num_epochs} ===")
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

        optimizer.zero_grad()
        for step, batch in enumerate(progress_bar):
            x = batch['input'].to(device)
            gid = batch['global_ids'].to(device)
            pid = batch['packet_ids'].to(device)
            chunk_mask = batch['chunk_mask'].to(device)
            labels = batch['label'].to(device)

            out = model(x, gid, pid, chunk_mask, labels)
            # loss of each batch should be divided by accum_steps to ensure that
            # the accumulated gradients are equivalent to increasing the batch size
            loss = out['loss'] / accum_steps
            logits = out['logits']

            loss.backward()
            total_loss += loss.item()

            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

            # accumulate
            if (step + 1) % accum_steps == 0 or (step + 1) == len(dataloader):
                optimizer.step()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            avg_loss = total_loss / (progress_bar.n + 1)
            progress_bar.set_postfix(loss=avg_loss)

        acc = accuracy_score(all_labels, all_preds)
        p, r, f1, _ = precision_recall_fscore_support(all_labels,
                                                      all_preds,
                                                      average='weighted',
                                                      zero_division=0)
        _, _, f1_macro, _ = precision_recall_fscore_support(all_labels,
                                                            all_preds,
                                                            average='macro',
                                                            zero_division=0)
        print(f"Epoch {epoch} finished. Average Loss: {avg_loss:.4f}")
        print(
            f"Accuracy: {acc:.4f} | Precision: {p:.4f} | Recall: {r:.4f} | Weighted F1: {f1:.4f} | Macro F1: {f1_macro:.4f}"
        )
        # === Evaluate on Test Set for TTA ===
        model.eval()
        test_preds, test_labels = [], []
        with torch.no_grad():
            for batch in tqdm(test_dataloader, desc="Evaluating"):
                x = batch['input'].to(device)
                gid = batch['global_ids'].to(device)
                pid = batch['packet_ids'].to(device)
                chunk_mask = batch['chunk_mask'].to(device)
                labels = batch['label'].to(device)

                out = model(x, gid, pid, chunk_mask)
                logits = out['logits']
                preds = torch.argmax(logits, dim=1)

                test_preds.extend(preds.cpu().tolist())
                test_labels.extend(labels.cpu().tolist())

        test_acc = accuracy_score(test_labels, test_preds)
        elapsed_time = time.time() - start_time
        tta_records.append((elapsed_time, test_acc))
        print(
            f"[TTA] Time: {elapsed_time:.2f}s | Test Accuracy: {test_acc:.4f}")

    return model, tta_records


def save_tta_json(tta_records, save_path="tta_records.json"):
    with open(save_path, "w") as f:
        json.dump(tta_records, f, indent=2)


def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            x = batch['input'].to(device)
            gid = batch['global_ids'].to(device)
            pid = batch['packet_ids'].to(device)
            chunk_mask = batch['chunk_mask'].to(device)
            labels = batch['label'].to(device)
            out = model(x, gid, pid, chunk_mask)
            logits = out['logits']
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    acc = accuracy_score(all_labels, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(all_labels,
                                                  all_preds,
                                                  average='weighted',
                                                  zero_division=0)
    _, _, f1_macro, _ = precision_recall_fscore_support(all_labels,
                                                        all_preds,
                                                        average='macro',
                                                        zero_division=0)
    print("\nEvaluation Results:")
    print(f"Accuracy:      {acc:.4f}")
    print(f"Weighted F1:   {f1:.4f}")
    print(f"Macro F1:      {f1_macro:.4f}")
    print(f"Precision:     {p:.4f}")
    print(f"Recall:        {r:.4f}")
    return all_preds, all_labels


def load_pretrained_encoder_weights(encoder, pretrained_path):
    print(f"Loading encoder weights from: {pretrained_path}")
    ckpt = torch.load(pretrained_path, map_location="cpu")
    state_dict = ckpt[
        "model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # extract encoder weight
    encoder_keys = encoder.state_dict().keys()
    filtered_state_dict = {
        k: v
        for k, v in state_dict.items() if k in encoder_keys
    }

    missing_keys, unexpected_keys = encoder.load_state_dict(
        filtered_state_dict, strict=False)
    print("Encoder weights loaded.")
    if missing_keys:
        print(f"Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"Unexpected keys: {unexpected_keys}")


def cosine_schedule_with_warmup(warmup_steps, total_steps):

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def save_predictions(preds,
                     labels,
                     output_dir="./output",
                     filename="eval_results.npz"):
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    np.savez(save_path, y_true=np.array(labels), y_pred=np.array(preds))
    print(f"Predictions saved to {save_path}")


class MambaConfig:

    def __init__(self):
        self.stride_size = 8
        self.encoder_dim = 256
        self.encoder_expand = 2
        self.dropout = 0.1
        self.num_encoder_layers = 4
        self.max_global_pos = 40960
        self.max_packet_id = 4096
        self.max_patch_per_chunk = 256


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dir = "./mamba_vpn_service_train"
    test_dir = "./mamba_vpn_service_eval"
    pretrained_path = "./checkpoint_4layer75_epoch3.pth"

    batch_size = 1
    accum_steps = 16
    num_epochs = 50

    def reset_all_weights(model):
        for module in model.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()

    # fine-tune
    train_set, label2id = build_flowmamba_classification_dataset(train_dir,
                                                                 num_proc=1)
    train_loader = DataLoader(train_set,
                              batch_size=batch_size,
                              shuffle=True,
                              collate_fn=flow_collate_fn,
                              num_workers=0)
    test_set, label2id = build_flowmamba_classification_dataset(test_dir,
                                                                num_proc=1)
    test_loader = DataLoader(test_set,
                             batch_size=batch_size,
                             shuffle=False,
                             collate_fn=flow_collate_fn,
                             num_workers=0)
    config = MambaConfig()
    model = FlowMambaClassifier(config, num_classes=len(label2id)).to(device)
    #reset_all_weights(model)
    load_pretrained_encoder_weights(model.encoder, pretrained_path)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=1e-3,
                                  weight_decay=0.01)
    total_steps = len(train_loader) * num_epochs
    scheduler = LambdaLR(optimizer,
                         lr_lambda=cosine_schedule_with_warmup(
                             warmup_steps=0.1 * total_steps,
                             total_steps=total_steps))

    trained_model, tta_records = train_classifier(model=model,
                                                  dataloader=train_loader,
                                                  test_dataloader=test_loader,
                                                  optimizer=optimizer,
                                                  scheduler=scheduler,
                                                  device=device,
                                                  num_epochs=num_epochs,
                                                  accum_steps=accum_steps)

    save_tta_json(tta_records, "mamba_tta_service.json")
    torch.save(model.state_dict(), "flowmamba_vpn_service.pth")

    # evaluation
    test_set, label2id = build_flowmamba_classification_dataset(test_dir,
                                                                num_proc=1)
    test_loader = DataLoader(test_set,
                             batch_size=batch_size,
                             shuffle=False,
                             collate_fn=flow_collate_fn,
                             num_workers=0)
    # config = MambaConfig()
    # model = FlowMambaClassifier(config, num_classes=len(label2id))
    # model.load_state_dict(
    #     torch.load("flowmamba_malware.pth", map_location='cpu'))
    # model.to(device)
    model.eval()
    preds, labels = evaluate(model, test_loader, device)
    save_predictions(preds,
                     labels,
                     output_dir="./output",
                     filename="vpn_service_mamba_predictions.npz")


if __name__ == "__main__":
    main()
