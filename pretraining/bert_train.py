from torch.utils.data import Dataset, DataLoader
import os
import torch
from transformers import (AlbertTokenizerFast, BertConfig, BertForMaskedLM,
                          DataCollatorForLanguageModeling, TrainingArguments,
                          Trainer)
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from accelerate import Accelerator

accelerator = Accelerator()


def p(*args, **kwargs):
    if accelerator.is_main_process:
        print(*args, **kwargs, flush=True)


def prepare_tokenizer(spm_model_path: str, model_max_length: int = 512):
    """Prepare the tokenizer from a SentencePiece model file."""
    tokenizer = AlbertTokenizerFast(
        vocab_file=spm_model_path,
        do_lower_case=False,
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    # Add additional special tokens
    special_tokens = {
        'cls_token': '[FLOW_START]',
        'sep_token': '[FLOW_END]',
        'additional_special_tokens': ['[PACKET_START]', '[PACKET_END]']
    }
    tokenizer.add_special_tokens(special_tokens)
    return tokenizer


def create_bert(tokenizer,
                hidden_size=768,
                layers=12,
                heads=12,
                intermediate=3072,
                max_pos=512,
                type_vocab=4096):
    """build a BERT model with the given parameters"""
    cfg = BertConfig(vocab_size=tokenizer.vocab_size,
                     hidden_size=hidden_size,
                     num_hidden_layers=layers,
                     num_attention_heads=heads,
                     intermediate_size=intermediate,
                     max_position_embeddings=max_pos,
                     type_vocab_size=type_vocab)
    model = BertForMaskedLM(cfg)
    model.resize_token_embeddings(len(tokenizer))
    return model


def encode_flow(flow: str,
                tokenizer,
                max_seq_len=512,
                stride=256,
                max_packet_segments=4096):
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
    for start in range(0, len(input_ids), stride):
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
            'token_type_ids': chunk_types
        })
    return samples


def build_datasets(train_path: str,
                   eval_path: str,
                   tokenizer,
                   max_len=512,
                   stride=256,
                   max_segs=4096,
                   num_proc=16):

    def read_raw(path):
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read().strip()
        flows = [x for x in raw.split('\n\n') if x.strip()]
        return {'flow': flows}

    p("\n[1/4] Loading raw train dataset...")
    train_raw = Dataset.from_dict(read_raw(train_path))
    p("[2/4] Loading raw eval dataset...")
    eval_raw = Dataset.from_dict(read_raw(eval_path))

    def tokenize_fn(examples):
        all_chunks = {
            'input_ids': [],
            'attention_mask': [],
            'token_type_ids': []
        }
        for flow in examples['flow']:
            chunks = encode_flow(flow, tokenizer, max_len, stride, max_segs)
            for chunk in chunks:
                for k in all_chunks:
                    all_chunks[k].append(chunk[k])
        return all_chunks

    p("[3/4] Tokenizing train set...")
    train_dataset = train_raw.map(
        tokenize_fn,
        batched=True,
        remove_columns=['flow'],
        num_proc=num_proc,
        writer_batch_size=2000,
        load_from_cache_file=False,
        desc="Tokenizing train set").with_format("torch")
    p("\nTrain dataset tokenization complete. Total samples:",
      len(train_dataset))

    p("\n[4/4] Tokenizing eval set...")
    eval_dataset = eval_raw.map(
        tokenize_fn,
        batched=True,
        remove_columns=['flow'],
        num_proc=num_proc,
        writer_batch_size=2000,
        load_from_cache_file=False,
        desc="Tokenizing eval set").with_format("torch")
    p("\nEval dataset tokenization complete. Total samples:",
      len(eval_dataset))

    return train_dataset, eval_dataset


def train_model(
        model,
        tokenizer,
        train_ds,
        #eval_ds,
        output_dir: str,
        epochs: int = 5,
        batch_size: int = 32):
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,
                                                    mlm=True,
                                                    mlm_probability=0.3)
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        #per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=1,
        eval_strategy='no',
        fp16=True,
        num_train_epochs=epochs,
        dataloader_num_workers=32,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=4,
        #eval_steps=5000,
        save_steps=10000,
        logging_steps=2000,
        save_total_limit=2,
        #resume_from_checkpoint=True
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        #eval_dataset=eval_ds,
        data_collator=data_collator)
    trainer.train(resume_from_checkpoint=True)


def main():
    train_path = './mawilab_words.txt'
    #eval_path = './eval_words.txt'
    tokenizer_path = './spm_toy.model'
    output_dir = './bert'
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = prepare_tokenizer(tokenizer_path)
    # train_ds = build_datasets(train_path, tokenizer, num_proc=1)
    train_ds = load_from_disk("train_ds")
    # eval_ds = load_from_disk("eval_ds")
    model = create_bert(tokenizer)
    train_model(
        model,
        tokenizer,
        train_ds,
        #eval_ds,
        output_dir=output_dir,
        epochs=3,
        batch_size=64)


if __name__ == "__main__":
    main()
