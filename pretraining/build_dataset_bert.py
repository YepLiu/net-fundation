from transformers import (AlbertTokenizerFast, BertConfig, BertForMaskedLM,
                          DataCollatorForLanguageModeling, TrainingArguments,
                          Trainer)
from datasets import Dataset, DatasetDict, load_dataset


def prepare_tokenizer(spm_model_path: str, model_max_length: int = 512):
    # Step 1: Load slow tokenizer from SentencePiece model
    tokenizer = AlbertTokenizerFast(
        vocab_file=spm_model_path,
        do_lower_case=False,
        unk_token="[UNK]",
        pad_token="[PAD]",
    )

    # Step 2: Add additional special tokens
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


def build_datasets(
        train_path: str,
        #eval_path: str,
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

    print("\n[1/2] Loading raw train dataset...")
    train_raw = Dataset.from_dict(read_raw(train_path))

    # print("[2/4] Loading raw eval dataset...")
    # eval_raw = Dataset.from_dict(read_raw(eval_path))

    def tokenize_fn(examples):
        all_chunks = {
            'input_ids': [],
            'attention_mask': [],
            'token_type_ids': []
        }
        for i, flow in enumerate(examples['flow']):
            try:
                chunks = encode_flow(flow, tokenizer)
                for chunk in chunks:
                    for k in all_chunks:
                        all_chunks[k].append(chunk[k])
            except Exception as e:
                print(f"[SKIP #{i}] Flow error: {str(e)[:80]}")
                continue

        return all_chunks

    print("[2/2] Tokenizing train set...")
    train_dataset = train_raw.map(
        tokenize_fn,
        batched=True,
        remove_columns=['flow'],
        num_proc=num_proc,
        writer_batch_size=1000,
        load_from_cache_file=False,
        desc="Tokenizing train set").with_format("torch")
    print("\nTrain dataset tokenization complete. Total samples:",
          len(train_dataset))

    return train_dataset  #, eval_dataset


def main():
    train_path = './mawilab_words.txt'
    # eval_path = './eval_words.txt'
    tokenizer_path = './spm_toy.model'
    output_dir = './bert'
    tokenizer = prepare_tokenizer(tokenizer_path)
    train_ds = build_datasets(train_path, tokenizer, num_proc=1)
    train_ds.save_to_disk("train_ds")
    #eval_ds.save_to_disk("eval_ds")


if __name__ == "__main__":
    main()
