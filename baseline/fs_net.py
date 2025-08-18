import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import time
import json


class BiGRULayer(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_dim,
                          hidden_dim,
                          num_layers=num_layers,
                          dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=True,
                          batch_first=True)

    def forward(self, x):  # fixed length, no need for lengths
        out, h = self.gru(x)
        h = torch.cat([h[-2], h[-1]], dim=1)
        return h, out


class FSNetDataset2way(Dataset):

    def __init__(self,
                 jsonl_path,
                 length_bins=128,
                 status_bins=32,
                 max_len=200):
        self.data = []
        self.length_bins = length_bins
        self.status_bins = status_bins
        self.max_len = max_len
        self.max_val = 1514.0
        with open(jsonl_path) as f:
            for line in f:
                obj = json.loads(line)
                obj['length'] = self.quantize_length(obj['length'])
                obj['status'] = [int(x) for x in obj['status']]  # 保证都是int
                self.data.append(obj)

    def quantize_length(self, lengths):
        return [
            int(
                min(self.length_bins -
                    1, max(1, round(l / self.max_val *
                                    (self.length_bins - 1))))) if l > 0 else 0
            for l in lengths
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "length": torch.tensor(item["length"], dtype=torch.long),
            "status": torch.tensor(item["status"], dtype=torch.long),
            "label": torch.tensor(item["label"], dtype=torch.long)
        }


class FSNet2way(nn.Module):

    def __init__(self, config):
        super().__init__()
        # Length channel
        self.length_embedding = nn.Embedding(config.length_vocab_size,
                                             config.embedding_dim,
                                             padding_idx=0)
        self.length_encoder = BiGRULayer(config.embedding_dim,
                                         config.hidden_dim, config.num_layers,
                                         config.dropout)

        # Status channel
        self.status_embedding = nn.Embedding(config.status_vocab_size,
                                             config.status_embedding_dim,
                                             padding_idx=0)
        self.status_encoder = BiGRULayer(config.status_embedding_dim,
                                         config.status_hidden_dim,
                                         config.num_layers, config.dropout)

        # fused decoder
        fused_dim = config.hidden_dim * 2 + config.status_hidden_dim * 2
        self.decoder = BiGRULayer(fused_dim, config.hidden_dim,
                                  config.num_layers, config.dropout)
        self.reconstruct = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim), nn.ReLU(),
            nn.Linear(config.hidden_dim, config.length_vocab_size))

        # fusion
        fusion_dim = config.hidden_dim * 2 * 3  #(config.hidden_dim * 2 + config.status_hidden_dim * 2) * 3
        self.gate = nn.Sequential(nn.Linear(fusion_dim, 256), nn.Sigmoid())
        self.update = nn.Sequential(nn.Linear(fusion_dim, 256), nn.Tanh())
        self.compress = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim * 2), nn.SELU(),
            nn.Dropout(config.dropout))
        self.classifier = nn.Linear(config.hidden_dim * 2, config.num_classes)

        self.rec_loss_weight = config.rec_loss_weight
        self.vocab_size = config.length_vocab_size

    def forward(self, length, status):
        mask = (length != 0).float()
        # Length
        length_emb = self.length_embedding(length)
        length_fea, _ = self.length_encoder(length_emb)
        # Status
        status_emb = self.status_embedding(status)
        status_fea, _ = self.status_encoder(status_emb)
        # fusion
        feat_fused = torch.cat([length_fea, status_fea], dim=1)
        # input for decoder
        dec_input = feat_fused.unsqueeze(1).repeat(1, length.size(1), 1)
        d_fea, decoder_out = self.decoder(dec_input)
        logits_rec = self.reconstruct(decoder_out)
        rec_loss = F.cross_entropy(logits_rec.view(-1, self.vocab_size),
                                   length.view(-1),
                                   reduction='none')
        rec_loss = (rec_loss * mask.view(-1)).sum() / mask.sum()
        # fusion classification
        fusion_input = torch.cat([length_fea, d_fea, length_fea * d_fea],
                                 dim=1)
        #print(length_fea.shape, d_fea.shape, feat_fused.shape, fusion_input.shape)
        gate = self.gate(fusion_input)
        update = self.update(fusion_input)
        fused = gate * length_fea + (1 - gate) * update
        feature = self.compress(fused)
        logits = self.classifier(feature)
        return logits, rec_loss


def train_fsnet2way(train_path, config):
    train_dataset = FSNetDataset2way(train_path,
                                     length_bins=config.length_vocab_size,
                                     status_bins=config.status_vocab_size)
    test_dataset = FSNetDataset2way(test_path,
                                    length_bins=config.length_vocab_size,
                                    status_bins=config.status_vocab_size)

    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)

    model = FSNet2way(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    start_time = time.time()
    tta_records = []

    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0.0
        correct, total = 0, 0
        for batch in train_loader:
            length = batch['length'].to(config.device)
            status = batch['status'].to(config.device)
            label = batch['label'].to(config.device)

            logits, rec_loss = model(length, status)
            cls_loss = F.cross_entropy(logits, label)
            loss = cls_loss + config.rec_loss_weight * rec_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * length.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        acc = correct / total
        avg_loss = total_loss / total
        print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}, Acc: {acc:.4f}")

        model.eval()
        test_acc = eval_on_testset2way(model, test_loader, config)['acc']
        elapsed_time = time.time() - start_time
        tta_records.append((elapsed_time, test_acc))
        print(
            f"[TTA] Time: {elapsed_time:.2f}s | Test Accuracy: {test_acc:.4f}")

    return model, tta_records


def eval_on_testset2way(model, test_loader, config):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            length = batch['length'].to(config.device)
            status = batch['status'].to(config.device)
            label = batch['label'].to(config.device)
            logits, rec_loss = model(length, status)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(label.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro')
    _, _, f1_weighted, _ = precision_recall_fscore_support(all_labels,
                                                           all_preds,
                                                           average='weighted')

    # print(f"[Test] Acc: {acc:.4f}")
    # print(
    #     f"[Test] Macro  Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1_macro:.4f}"
    # )
    # print(f"[Test] Weighted F1: {f1_weighted:.4f}")

    return {
        "acc": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted
    }


def save_tta_json(tta_records, save_path="tta_records.json"):
    #os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(tta_records, f, indent=2)


class Config2way:
    length_vocab_size = 128
    status_vocab_size = 32
    embedding_dim = 64
    hidden_dim = 128
    status_embedding_dim = 32
    status_hidden_dim = 64
    num_layers = 2
    dropout = 0.3
    num_classes = 15
    rec_loss_weight = 1.0

    batch_size = 64
    num_epochs = 50
    lr = 1e-3
    device = "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    # USTC
    config2 = Config2way()
    train_path = "./fsnet_processed/fsnet_train.json"
    test_path = "./fsnet_processed/fsnet_test.json"
    fs_net2, tta = train_fsnet2way(train_path, config2)
    save_tta_json(tta, "fs_tta_ustc.json")
    test_dataset = FSNetDataset2way(test_path)
    test_loader = DataLoader(test_dataset,
                             batch_size=config2.batch_size,
                             shuffle=False)
    results = eval_on_testset2way(fs_net2, test_loader, config2)
    print(results)

    # # VPN-Service
    # class Config2way:
    #     length_vocab_size = 128
    #     status_vocab_size = 32
    #     embedding_dim = 64
    #     hidden_dim = 128
    #     status_embedding_dim = 32
    #     status_hidden_dim = 64
    #     num_layers = 2
    #     dropout = 0.3
    #     num_classes = 12
    #     rec_loss_weight = 1.0

    #     batch_size = 64
    #     num_epochs = 50
    #     lr = 1e-3
    #     device = "cuda" if torch.cuda.is_available() else "cpu"

    # config2 = Config2way()
    # train_path = "./fsnet_processed_vpn/fsnet_train.json"
    # test_path = "./fsnet_processed_vpn/fsnet_test.json"
    # fs_net2_vpn, tta = train_fsnet2way(train_path, config2)
    # save_tta_json(tta, "fs_tta_vpn.json")

    # VPN-App
    # class Config2way:
    #     length_vocab_size = 128
    #     status_vocab_size = 32
    #     embedding_dim = 64
    #     hidden_dim = 128
    #     status_embedding_dim = 32
    #     status_hidden_dim = 64
    #     num_layers = 2
    #     dropout = 0.3
    #     num_classes = 16
    #     rec_loss_weight = 1.0

    #     batch_size = 64
    #     num_epochs = 50
    #     lr = 1e-3
    #     device = "cuda" if torch.cuda.is_available() else "cpu"

    # config2 = Config2way()
    # train_path = "./fsnet_processed_app/fsnet_train.json"
    # test_path = "./fsnet_processed_app/fsnet_test.json"
    # fs_net2_app, tta = train_fsnet2way(train_path, config2)
    # save_tta_json(tta, "fs_tta_app.json")
