import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import time
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class AttLSTMDataset(Dataset):

    def __init__(self, json_path):
        self.samples = []
        with open(json_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        data = torch.tensor(item['input'],
                            dtype=torch.float32)  # shape: [10, 1500]
        label = torch.tensor(item['label'], dtype=torch.long)
        return data, label


class AttLSTM(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(config.input_dim,
                            config.hidden_size,
                            num_layers=config.num_layers,
                            bidirectional=True,
                            batch_first=True,
                            dropout=config.dropout)
        self.w = nn.Parameter(torch.zeros(config.hidden_size * 2))
        self.fc1 = nn.Linear(config.hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, config.num_classes)

    def forward(self, x):  # x: [B, 10, 1500]
        H, _ = self.lstm(x)
        M = torch.tanh(H)
        alpha = F.softmax(torch.matmul(M, self.w), dim=1).unsqueeze(-1)
        out = torch.sum(H * alpha, dim=1)
        out = F.relu(out)
        out = self.fc1(out)
        return self.fc2(out)


def train_model(train_path, test_path, config):
    train_dataset = AttLSTMDataset(train_path)
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True)
    test_dataset = AttLSTMDataset(test_path)
    test_loader = DataLoader(test_dataset,
                             batch_size=config.batch_size,
                             shuffle=False)

    model = AttLSTM(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    tta_records = []
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0.0
        correct, total = 0, 0

        for x, y in train_loader:
            x, y = x.to(config.device), y.to(config.device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        acc = correct / total
        avg_loss = total_loss / total
        print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}, Acc: {acc:.4f}")

        model.eval()
        test_acc = eval_model(model, test_loader, config)['acc']
        elapsed_time = time.time() - start_time
        tta_records.append((elapsed_time, test_acc))
    return model, tta_records


def eval_model(model, test_loader, config):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(config.device), y.to(config.device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro')
    _, _, f1_weighted, _ = precision_recall_fscore_support(all_labels,
                                                           all_preds,
                                                           average='weighted')

    # print(
    #     f"[Test] Acc: {acc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | Macro-F1: {f1_macro:.4f} | Weighted-F1: {f1_weighted:.4f}"
    # )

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


class Config:
    input_dim = 1500
    hidden_size = 100
    num_layers = 2
    dropout = 0.1
    num_classes = 15
    batch_size = 64
    num_epochs = 25
    lr = 1e-3
    device = "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    config = Config()
    train_path = "./lstm_processed/lstm_train.json"
    test_path = "./lstm_processed/lstm_test.json"
    model, tta = train_model(train_path, test_path, config)
    save_tta_json(tta, "lstm_tta_ustc.json")
    test_dataset = AttLSTMDataset(test_path)
    test_loader = DataLoader(test_dataset,
                             batch_size=config.batch_size,
                             shuffle=False)
    results = eval_model(model, test_loader, config)
    print(results)

    # # VPN-Service
    # class Config:
    #     input_dim = 1500
    #     hidden_size = 100
    #     num_layers = 2
    #     dropout = 0.1
    #     num_classes = 12
    #     batch_size = 64
    #     num_epochs = 25
    #     lr = 1e-3
    #     device = "cuda" if torch.cuda.is_available() else "cpu"

    # config = Config()
    # train_path = "./lstm_processed_vpn/lstm_train.json"
    # test_path = "./lstm_processed_vpn/lstm_test.json"
    # model, tta = train_model(train_path, test_path, config)
    # save_tta_json(tta, "lstm_tta_vpn.json")
    # test_dataset_vpn = AttLSTMDataset(test_path)
    # test_loader_vpn = DataLoader(test_dataset_vpn,
    #                             batch_size=config.batch_size,
    #                             shuffle=False)
    # results_vpn = eval_model(model, test_loader_vpn, config)
    # print(results_vpn)

    # VPN-App
    # class Config:
    #     input_dim = 1500
    #     hidden_size = 100
    #     num_layers = 2
    #     dropout = 0.1
    #     num_classes = 16
    #     batch_size = 64
    #     num_epochs = 50
    #     lr = 1e-3
    #     device = "cuda" if torch.cuda.is_available() else "cpu"

    # config = Config()
    # train_path = "./lstm_processed_app/lstm_train.json"
    # test_path = "./lstm_processed_app/lstm_test.json"
    # model, tta = train_model(train_path, test_path, config)
    # save_tta_json(tta, "lstm_tta_app.json")

    # test_dataset_app = AttLSTMDataset(test_path)
    # test_loader_app = DataLoader(test_dataset_app,
    #                             batch_size=config.batch_size,
    #                             shuffle=False)
    # results_app = eval_model(model, test_loader_app, config)
    # results_app
