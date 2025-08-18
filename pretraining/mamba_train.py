import torch
import torch.nn as nn
from mamba_ssm import Mamba2
# from mamba_ssm.ops.triton.layernorm import RMSNorm
from torch.utils.data import Dataset, DataLoader
import json
from datasets import Dataset, load_from_disk
from typing import List, Dict
from tqdm import tqdm
from torch.optim.lr_scheduler import LambdaLR


# Mamba2 Encoder block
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


# Mamba2 Decoder block
class MambaDecoder(nn.Module):

    def __init__(self, dim=128, expand=2, dropout=0.1):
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


# RMS Norm
# class RMSNorm(nn.Module):

#     def __init__(self, dim, eps=1e-5):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.ones(dim))

#     def forward(self, x):
#         norm = x.norm(2, dim=-1, keepdim=True)
#         return x / (norm / math.sqrt(x.shape[-1] + self.eps)) * self.weight


# Dataset
class FlowMambaDataset(Dataset):

    def __init__(self, jsonl_path, max_len=1600, stride=800, stride_size=8):
        self.samples = []
        with open(jsonl_path) as f:
            for line in f:
                obj = json.loads(line)
                byte_seq = obj["byte_seq"]
                pkt_lengths = obj["pkt_lens"]
                pkt_ids = []
                ptr = 0
                for i, l in enumerate(pkt_lengths):
                    pkt_ids.extend([i] * l)
                    ptr += l

                for start in range(0, len(byte_seq) - stride, stride):
                    chunk = byte_seq[start:start + max_len]
                    if len(chunk) < max_len:
                        chunk += [0] * (max_len - len(chunk))
                    patch_ids = [i // stride_size for i in range(len(chunk))]
                    packet_ids = [
                        pkt_ids[i] if i < len(pkt_ids) else 0
                        for i in range(start, start + max_len)
                    ]
                    global_ids = [
                        start + i for i in range(0, max_len, stride_size)
                    ]
                    self.samples.append({
                        "input": chunk,
                        "global_ids": global_ids,
                        "packet_ids": packet_ids[::stride_size]
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return {
            "input": torch.tensor(item["input"], dtype=torch.float32),
            "global_ids": torch.tensor(item["global_ids"], dtype=torch.long),
            "packet_ids": torch.tensor(item["packet_ids"], dtype=torch.long)
        }


def encode_flow_mamba(byte_seq,
                      pkt_lens,
                      max_len,
                      stride,
                      stride_size,
                      max_pkt_id=4096,
                      max_global_pos=65536):
    pkt_ids = []
    for i, l in enumerate(pkt_lens):
        pkt_ids.extend([min(i, max_pkt_id - 1)] * l)

    total_len = len(byte_seq)
    start_positions = list(range(0, total_len, stride))
    if start_positions[-1] + max_len > total_len:
        start_positions = start_positions[:-1]
    start_positions.append(max(0, total_len - max_len))

    samples = []
    for start in start_positions:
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
            "input": chunk,
            "global_ids": global_ids,
            "packet_ids": packet_ids
        })
    return samples


def build_flowmamba_dataset(jsonl_path,
                            max_len=1600,
                            stride=800,
                            stride_size=8,
                            num_proc=8):

    def read_jsonl_batched(path):
        byte_seq_list = []
        pkt_lens_list = []
        with open(path, 'r') as f:
            for line in f:
                obj = json.loads(line)
                byte_seq_list.append(obj["byte_seq"])
                pkt_lens_list.append(obj["pkt_lens"])
        return {"byte_seq": byte_seq_list, "pkt_lens": pkt_lens_list}

    print("[1/3] Loading JSONL...")
    raw_dict = read_jsonl_batched(jsonl_path)
    raw_dataset = Dataset.from_dict(raw_dict)

    print("[2/3] Encoding data with sliding window...")

    def tokenize_fn(examples):
        input_chunks, global_id_chunks, packet_id_chunks = [], [], []
        for i, (byte_seq, pkt_lens) in enumerate(
                zip(examples["byte_seq"], examples["pkt_lens"])):
            if len(byte_seq) != sum(pkt_lens):
                print(
                    f"Mismatch at example {i}: len(byte_seq) = {len(byte_seq)}, sum(pkt_lens) = {sum(pkt_lens)}"
                )
            if not pkt_lens:
                print(f"Empty pkt_lens at {i}")
            chunks = encode_flow_mamba(byte_seq, pkt_lens, max_len, stride,
                                       stride_size)
            for chunk in chunks:
                input_chunks.append(chunk["input"])
                global_id_chunks.append(chunk["global_ids"])
                packet_id_chunks.append(chunk["packet_ids"])
        return {
            "input": input_chunks,
            "global_ids": global_id_chunks,
            "packet_ids": packet_id_chunks
        }

    tokenized_dataset = raw_dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=num_proc,
        remove_columns=["byte_seq", "pkt_lens"],
        # writer_batch_size=1000,
        load_from_cache_file=False,
        desc="Building FlowMamba Dataset")

    print("[3/3] Formatting as torch tensors...")
    return tokenized_dataset.with_format("torch")


# Model
class FlowMamba(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.patch_size = config.stride_size
        self.encoder_dim = config.encoder_dim
        self.decoder_dim = config.decoder_dim
        self.mask_ratio = config.mask_ratio

        self.patch_embed = nn.Conv1d(1,
                                     config.encoder_dim,
                                     kernel_size=self.patch_size,
                                     stride=self.patch_size)
        self.encoder_blocks = nn.Sequential(*[
            MambaEncoder(config.encoder_dim, config.encoder_expand,
                         config.dropout)
            for _ in range(config.num_encoder_layers)
        ])

        self.decoder_embed = nn.Linear(config.encoder_dim, config.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.decoder_dim))
        self.decoder_blocks = nn.Sequential(*[
            MambaDecoder(config.decoder_dim, config.decoder_expand,
                         config.dropout)
            for _ in range(config.num_decoder_layers)
        ])
        self.decoder_pred = nn.Linear(config.decoder_dim, self.patch_size)

        self.global_pos_embed = nn.Parameter(
            torch.zeros(config.max_global_pos, config.encoder_dim))
        self.packet_embed = nn.Embedding(config.max_packet_id + 1,
                                         config.encoder_dim)
        self.encoder_pos_embed = nn.Parameter(
            torch.zeros(1, config.max_patch_per_chunk, config.encoder_dim))

        self.norm_pix_loss = config.norm_pix_loss
        nn.init.trunc_normal_(self.global_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.encoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward_encoder(self, x, global_ids, packet_ids):
        x = self.patch_embed(x.unsqueeze(1)).transpose(1, 2)  # (B, L, D)
        B, L, D = x.shape
        x = x + self.encoder_pos_embed[:, :L, :] + self.global_pos_embed[
            global_ids] + self.packet_embed(packet_ids)

        len_keep = int(L * (1 - self.mask_ratio))
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x,
                                dim=1,
                                index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([B, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        x_encoded = self.encoder_blocks(x_masked)
        return x_encoded, mask, ids_restore

    def forward_decoder(self, x_encoded, ids_restore):
        x = self.decoder_embed(x_encoded)
        B, L, D = x.shape
        total_len = ids_restore.shape[1]
        mask_tokens = self.mask_token.repeat(B, total_len - L, 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_,
                          dim=1,
                          index=ids_restore.unsqueeze(-1).repeat(1, 1, D))
        x = self.decoder_blocks(x_)
        x = self.decoder_pred(x)
        return x

    def forward_loss(self, imgs, pred, mask):
        target = imgs.reshape(imgs.shape[0], -1, self.patch_size)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6)**0.5
        loss = ((pred - target)**2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum()

    def forward(self, imgs, global_ids, packet_ids):
        x_encoded, mask, ids_restore = self.forward_encoder(
            imgs, global_ids, packet_ids)
        pred = self.forward_decoder(x_encoded, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask


# Learning rate scheduler
def linear_schedule_with_warmup(optimizer, warmup_steps, total_steps):

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step) /
            float(max(1, total_steps - warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


# Training
def train_one_epoch(model, dataloader, optimizer, device, scheduler=None):
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    progress_bar = tqdm(total=num_batches, desc="Training", leave=False)

    for step, batch in enumerate(dataloader):
        x, gid, pid = batch

        x = x.to(device)
        gid = gid.to(device)
        pid = pid.to(device)

        loss, _, _ = model(x, gid, pid)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss += loss.item()
        avg_loss = total_loss / (step + 1)
        progress_bar.set_postfix(loss=avg_loss)
        progress_bar.update(1)

    progress_bar.close()
    return total_loss / num_batches


def train_model(model,
                dataloader,
                optimizer,
                device,
                num_epochs=10,
                scheduler=None):
    model.to(device)
    for epoch in range(1, num_epochs + 1):
        print(f"\n=== Epoch {epoch}/{num_epochs} ===")
        model.train()
        total_loss = 0
        num_batches = len(dataloader)
        progress_bar = tqdm(total=num_batches,
                            desc=f"Epoch {epoch}",
                            leave=False)

        for step, batch in enumerate(dataloader):
            x, gid, pid = batch
            x = x.to(device)
            gid = gid.to(device)
            pid = pid.to(device)

            loss, _, _ = model(x, gid, pid)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()

            total_loss += loss.item()
            avg_loss = total_loss / (step + 1)
            progress_bar.set_postfix(loss=avg_loss)
            progress_bar.update(1)

        progress_bar.close()
        print(f"Epoch {epoch} finished. Average Loss: {avg_loss:.4f}")

    return model, epoch, avg_loss


class MambaConfig:

    def __init__(self):
        self.encoder_dim = 256
        self.encoder_expand = 2
        self.decoder_dim = 128
        self.decoder_expand = 2
        self.num_encoder_layers = 4
        self.num_decoder_layers = 2
        self.dropout = 0.1
        self.max_global_pos = 65536
        self.max_packet_id = 4096
        self.max_patch_per_chunk = 256
        self.stride_size = 8
        self.norm_pix_loss = True
        self.mask_ratio = 0.9


def collate_fn_mamba(batch):
    input_tensor = torch.stack(
        [x["input"].clone().detach().float() for x in batch])
    global_ids_tensor = torch.stack(
        [x["global_ids"].clone().detach().long() for x in batch])
    packet_ids_tensor = torch.stack(
        [x["packet_ids"].clone().detach().long() for x in batch])
    return input_tensor, global_ids_tensor, packet_ids_tensor


def main():
    data_path = './mamba_mawi.jsonl'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = MambaConfig()
    model = FlowMamba(config).to(device)
    dataset = build_flowmamba_dataset(jsonl_path=data_path, num_proc=1)
    dataset.save_to_disk("mamba_ds")
    dataset = load_from_disk("mamba_ds")
    dataloader = DataLoader(dataset,
                            batch_size=128,
                            shuffle=True,
                            num_workers=0,
                            collate_fn=collate_fn_mamba)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=1e-3,
                                  weight_decay=0.01)
    total_steps = len(dataloader) * 10
    scheduler = linear_schedule_with_warmup(optimizer,
                                            warmup_steps=0.1 * total_steps,
                                            total_steps=total_steps)

    trained_model, epoch, loss = train_model(model=model,
                                             dataloader=dataloader,
                                             optimizer=optimizer,
                                             device=device,
                                             num_epochs=3,
                                             scheduler=scheduler)
    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': trained_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict':
            scheduler.state_dict() if scheduler else None,
            'loss': loss,
        }, f'checkpoint_epoch{epoch}.pth')


if __name__ == "__main__":
    main()
