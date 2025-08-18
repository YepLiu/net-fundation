import os
from scapy.all import PcapReader, PcapWriter, Ether, IP, IPv6, TCP
from collections import defaultdict
import binascii
import gzip
import os
import json
from pathlib import Path
import binascii
import time
import sys
import jsonlines
import random


def extract_tcp_flow_auto(input_pcap, jsonl_writer, min_packets=3):
    """Extract TCP headers from a single pcap file and write to the shared writer"""
    flows = defaultdict(list)
    with PcapReader(input_pcap) as pcap_reader:
        for pkt in pcap_reader:
            try:
                has_ethernet = pkt.haslayer(Ether)
                eth_len = len(pkt[Ether]) if has_ethernet else 0

                if pkt.haslayer(IP) and pkt.haslayer(TCP):
                    ip_pkt = pkt[IP]
                    tcp_pkt = pkt[TCP]
                    proto = ip_pkt.proto
                    # ip_header_len = ip_pkt.ihl * 4
                    # tcp_header_len = tcp_pkt.dataofs * 4
                    # total_header_size = eth_len + ip_header_len + tcp_header_len
                    # raw_header = bytes(pkt)[:total_header_size]
                    # pcap_writer.write(raw_header)

                    # stats["ipv4_packets"] += 1

                elif pkt.haslayer(IPv6) and pkt.haslayer(TCP):
                    ip_pkt = pkt[IPv6]
                    tcp_pkt = pkt[TCP]
                    proto = ip_pkt.nh
                    # ipv6_header_len = 40
                    # if ipv6_pkt.nh != 6:
                    #     ipv6_header_len += 8
                    # tcp_header_len = tcp_pkt.dataofs * 4
                    # total_header_size = eth_len + ipv6_header_len + tcp_header_len
                    # raw_header = bytes(pkt)[:total_header_size]
                    # pcap_writer.write(raw_header)
                    # stats["ipv6_packets"] += 1

                else:
                    # stats["skipped_packets"] += 1
                    continue

            except Exception as e:
                # stats["skipped_packets"] += 1
                continue

            src_ip, dst_ip = ip_pkt.src, ip_pkt.dst
            src_port, dst_port = pkt[TCP].sport, pkt[TCP].dport

            flow_tuple = (src_ip, dst_ip, proto, src_port, dst_port)
            reverse_flow_tuple = (dst_ip, src_ip, proto, dst_port, src_port)
            timestamp = float(pkt.time)
            packet_info = {
                "timestamp": timestamp,
                "raw_packet": binascii.hexlify(bytes(pkt)).decode('ascii'),
                "length": len(bytes(pkt))
            }

            flow_key = reverse_flow_tuple if reverse_flow_tuple in flows else flow_tuple
            flows[flow_key].append(packet_info)

    # filter flows with at least min_packets
    valid_flows = {k: v for k, v in flows.items() if len(v) >= min_packets}
    num_invalid_flows = len(flows) - len(valid_flows)
    print(f"Total flows detected: {len(flows)}")
    print(f"Total valid flows with {min_packets}+ packets: {len(valid_flows)}")
    print(
        f"Total invalid flows with < {min_packets} packets: {num_invalid_flows}"
    )

    for flow_key, packets in valid_flows.items():
        packets.sort(key=lambda p: p["timestamp"])
        src_ip, dst_ip, proto, src_port, dst_port = flow_key
        flow_data = {
            "flow_id": f"{src_ip}_{dst_ip}_{proto}_{src_port}_{dst_port}",
            "duration": packets[-1]["timestamp"] - packets[0]["timestamp"],
            "packets": [p["raw_packet"] for p in packets],
            "lengths": [p["length"] for p in packets]
        }
        jsonl_writer.write(json.dumps(flow_data) + "\n")


def process_pcap_folder_to_jsonl(input_folder, output_folder, min_packets=3):
    """Process all pcap files in a folder and extract flows to JSONL files"""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith(".pcap") or filename.endswith(".pcapng"):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(
                output_folder, f"{os.path.splitext(filename)[0]}_flows.jsonl")
            print(f"Processing {input_path} ...")

            with open(output_path, "w") as jsonl_writer:
                extract_tcp_flow_auto(input_path, jsonl_writer, min_packets)

            print(f"Saved flows to {output_path}")


def split_train_eval(input_path,
                     output_path_train,
                     output_path_eval,
                     n_train,
                     n_eval,
                     seed=42):
    with open(input_path, 'r') as f:
        lines = f.readlines()

    total = len(lines)
    print(f"Total lines: {total}")

    random.seed(seed)
    indices = list(range(total))
    random.shuffle(indices)

    if total < n_train + n_eval:
        print(
            f"Total lines {total} is less than requested train {n_train} + eval {n_eval} samples."
        )
        mid = total // 2
        selected_a = indices[:mid]
        selected_b = indices[mid:]
    else:
        mid = None
        selected_a = indices[:n_train]
        selected_b = indices[n_train:n_train + n_eval]

    with open(output_path_train, 'w') as fa, open(output_path_eval, 'w') as fb:
        for idx in selected_a:
            fa.write(lines[idx])
        for idx in selected_b:
            fb.write(lines[idx])
    print(f"Wrote {n_train if not mid else mid} lines to {output_path_train}")
    print(
        f"Wrote {n_eval if not mid else (total-mid)} lines to {output_path_eval}"
    )


def process_jsonl_folder(input_folder,
                         output_folder_train,
                         output_folder_eval,
                         n_train=1100,
                         n_eval=1000,
                         seed=42):
    if not os.path.exists(output_folder_train):
        os.makedirs(output_folder_train)
    if not os.path.exists(output_folder_eval):
        os.makedirs(output_folder_eval)

    for filename in os.listdir(input_folder):
        if filename.endswith(".jsonl"):
            input_path = os.path.join(input_folder, filename)
            base = os.path.splitext(filename)[0]
            output_train = os.path.join(output_folder_train, f"{base}.jsonl")
            output_eval = os.path.join(output_folder_eval, f"{base}.jsonl")

            split_train_eval(input_path, output_train, output_eval, n_train,
                             n_eval, seed)


def merge_jsonl_files(input_folder, output_path, prefix):
    with open(output_path, 'w') as fout:
        for filename in os.listdir(input_folder):
            if filename.startswith(prefix) and filename.endswith(".jsonl"):
                full_path = os.path.join(input_folder, filename)
                print(f"Merging: {full_path}")
                with open(full_path, 'r') as fin:
                    for line in fin:
                        fout.write(line)
    print(f"Merged {output_path} successfully")


benign_folder = './USTC-TFC2016/Benign'
benign_output = './USTC-TFC2016/benign_fsnet'
mal_folder = './USTC-TFC2016/Malware'
mal_output = './USTC-TFC2016/malware_fsnet'
process_pcap_folder_to_jsonl(benign_folder, benign_output)
process_pcap_folder_to_jsonl(mal_folder, mal_output)

merge_jsonl_files("./USTC-TFC2016/benign_fsnet",
                  "./USTC-TFC2016/benign_fsnet/weibo_tcp_flows.jsonl", "Weibo")
merge_jsonl_files("./USTC-TFC2016/benign_fsnet",
                  "./USTC-TFC2016/benign_fsnet/smb_tcp_flows.jsonl", "SMB")

process_jsonl_folder("./USTC-TFC2016/benign_fsnet",
                     "./USTC-TFC2016/fsnet_train",
                     "./USTC-TFC2016/fsnet_eval",
                     n_train=1100,
                     n_eval=1000,
                     seed=42)

process_jsonl_folder("./USTC-TFC2016/malware_fsnet",
                     "./USTC-TFC2016/fsnet_train",
                     "./USTC-TFC2016/fsnet_eval",
                     n_train=1100,
                     n_eval=1000,
                     seed=42)


## FS-Net data preparation (USTC)
def get_direction(pkt, client_ip):
    if IP in pkt:
        return 0 if pkt[IP].src == client_ip else 1
    elif IPv6 in pkt:
        return 0 if pkt[IPv6].src == client_ip else 1
    return 0


def encode_tcp_state(pkt, client_ip=None):
    tcp = pkt[TCP]
    direction = get_direction(pkt, client_ip)
    flags = tcp.flags
    payload_len = len(tcp.payload)

    is_syn = flags & 0x02
    is_ack = flags & 0x10
    is_fin = flags & 0x01
    is_rst = flags & 0x04
    is_psh = flags & 0x08

    if is_syn and not is_ack:
        return 0 if direction == 0 else 14
    elif is_syn and is_ack:
        return 1 if direction == 1 else 14
    elif is_rst:
        return 6 if direction == 0 else 7
    elif is_fin:
        return 4 if direction == 0 else 5
    elif is_psh and is_ack:
        return 12 if direction == 0 else 13
    elif is_ack and payload_len == 0:
        return 8 if direction == 0 else 9
    elif is_ack and payload_len > 0:
        return 10 if direction == 0 else 11
    elif is_ack:
        return 2 if direction == 0 else 3
    else:
        return 14 if direction == 0 else 15


def flow_to_fsnet_format(flow_json, label, max_len=200):
    try:
        packets = flow_json["packets"]
        lengths = flow_json["lengths"]
        byte_packets = [bytes.fromhex(p) for p in packets]

        # 粗略推断方向
        first_ip = None
        try:
            first_pkt = Ether(byte_packets[0])
            if IP in first_pkt:
                first_ip = first_pkt[IP].src
            elif IPv6 in first_pkt:
                first_ip = first_pkt[IPv6].src
        except:
            pass

        status_seq = []
        for pkt_bytes in byte_packets:
            try:
                pkt = Ether(pkt_bytes)
                status = encode_tcp_state(pkt, client_ip=first_ip)
                status_seq.append(status)
            except:
                status_seq.append(0)

        # padding / truncate
        if len(status_seq) < max_len:
            status_seq += [0] * (max_len - len(status_seq))
            lengths += [0] * (max_len - len(lengths))
        else:
            status_seq = status_seq[:max_len]
            lengths = lengths[:max_len]

        return {"status": status_seq, "length": lengths, "label": label}
    except:
        return None


def convert_jsonl_folder(input_folder: Path, output_path: Path,
                         label_map: dict):
    all_samples = []
    for jsonl_path in sorted(input_folder.glob("*.jsonl")):
        label = jsonl_path.stem
        print(f"Processing {jsonl_path.name} as label '{label}'")
        with open(jsonl_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                sample = flow_to_fsnet_format(data, label)
                if sample:
                    all_samples.append(sample)

    with open(output_path, 'w') as out:
        for item in all_samples:
            item["label"] = label_map[item["label"]]
            out.write(json.dumps(item) + '\n')


def generate_label_map(jsonl_dir: Path):
    labels = sorted([f.stem for f in jsonl_dir.glob("*.jsonl")])
    return {label: idx for idx, label in enumerate(labels)}


train_dir = Path("./USTC-TFC2016/fsnet_train")
test_dir = Path("./USTC-TFC2016/fsnet_eval")
output_dir = Path("./USTC-TFC2016/fsnet_processed")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)

convert_jsonl_folder(train_dir, output_dir / "fsnet_train.json", label_map)
convert_jsonl_folder(test_dir, output_dir / "fsnet_test.json", label_map)

with open(output_dir / "label_map.json", 'w') as f:
    json.dump(label_map, f, indent=2)


# Att-BiLSTM data Preparation (USTC)
def parse_packet_content(pkt_hex: str,
                         max_len: int = 1500,
                         remove_l2=True,
                         remove_ip=True):
    try:
        raw = bytes.fromhex(pkt_hex)
        payload = raw
        pkt = Ether(raw)

        # rm L2 header（Ethernet）
        if remove_l2:
            if hasattr(pkt, 'payload'):
                pkt = pkt.payload
                payload = bytes(pkt)
            else:
                return [0.0] * max_len

        # rm IP address
        if remove_ip:
            if IP in pkt:
                pkt[IP].src = '0.0.0.0'
                pkt[IP].dst = '0.0.0.0'
                payload = bytes(pkt)
            elif IPv6 in pkt:
                pkt[IPv6].src = '::'
                pkt[IPv6].dst = '::'
                payload = bytes(pkt)

    except Exception:
        payload = raw

    # Padding or truncation to max_len
    payload = payload[:max_len] + b'\x00' * (max_len - len(payload)) if len(
        payload) < max_len else payload[:max_len]

    # Normalize to [0, 1]
    return [byte / 255.0 for byte in payload]


def flow_to_attention_format(flow_json,
                             label,
                             max_packets=10,
                             max_packet_len=1500,
                             remove_l2=False,
                             remove_ip=False):
    try:
        packets = flow_json["packets"][:max_packets]
        parsed = [
            parse_packet_content(pkt, max_packet_len, remove_l2, remove_ip)
            for pkt in packets
        ]

        while len(parsed) < max_packets:
            parsed.append([0.0] * max_packet_len)

        return {"input": parsed, "label": label}
    except:
        return None


def convert_jsonl_folder_lstm(input_folder: Path,
                              output_path: Path,
                              label_map: dict,
                              remove_l2=False,
                              remove_ip=False):
    all_samples = []
    for jsonl_path in sorted(input_folder.glob("*.jsonl")):
        label = jsonl_path.stem
        print(f"Processing {jsonl_path.name} as label '{label}'")
        with open(jsonl_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                sample = flow_to_attention_format(data,
                                                  label,
                                                  remove_l2=remove_l2,
                                                  remove_ip=remove_ip)
                if sample:
                    sample["label"] = label_map[sample["label"]]
                    all_samples.append(sample)

    with open(output_path, 'w') as out:
        for item in all_samples:
            out.write(json.dumps(item) + '\n')


def generate_label_map(jsonl_dir: Path):
    labels = sorted([f.stem for f in jsonl_dir.glob("*.jsonl")])
    return {label: idx for idx, label in enumerate(labels)}


train_dir = Path("./USTC-TFC2016/fsnet_train")
test_dir = Path("./USTC-TFC2016/fsnet_eval")
output_dir = Path("./USTC-TFC2016/lstm_processed")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)
convert_jsonl_folder_lstm(train_dir, output_dir / "lstm_train.json", label_map)
convert_jsonl_folder_lstm(test_dir, output_dir / "lstm_test.json", label_map)

## VPN
vpn_folder = './ISCXVPN2016/VPN'
vpn_output = './ISCXVPN2016/vpn_fsnet'
nvpn_folder = './ISCXVPN2016/NonVPN'
nvpn_output = './ISCXVPN2016/nonvpn_fsnet'
process_pcap_folder_to_jsonl(vpn_folder, vpn_output)
process_pcap_folder_to_jsonl(nvpn_folder, nvpn_output)

# service
prefix = ['CHAT', 'EMAIL', 'STREAM', 'FILE', 'VOIP', 'P2P']
for p in prefix:
    merge_jsonl_files(vpn_output,
                      f"./ISCXVPN2016/vpn_service_fsnet/{p}_vpn_flows.jsonl",
                      p)

for p in prefix:
    merge_jsonl_files(
        nvpn_output,
        f"./ISCXVPN2016/nonvpn_service_fsnet/{p}_nonvpn_flows.jsonl", p)

process_jsonl_folder("./ISCXVPN2016/vpn_service_fsnet",
                     "./ISCXVPN2016/fsnet_train",
                     "./ISCXVPN2016/fsnet_eval",
                     n_train=330,
                     n_eval=300,
                     seed=42)

process_jsonl_folder("./ISCXVPN2016/nonvpn_service_fsnet",
                     "./ISCXVPN2016/fsnet_train",
                     "./ISCXVPN2016/fsnet_eval",
                     n_train=330,
                     n_eval=300,
                     seed=42)

train_dir = Path("./ISCXVPN2016/fsnet_train")
test_dir = Path("./ISCXVPN2016/fsnet_eval")
output_dir = Path("./ISCXVPN2016/fsnet_processed")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)

convert_jsonl_folder(train_dir, output_dir / "fsnet_train.json", label_map)
convert_jsonl_folder(test_dir, output_dir / "fsnet_test.json", label_map)

with open(output_dir / "label_map.json", 'w') as f:
    json.dump(label_map, f, indent=2)

output_dir = Path("./ISCXVPN2016/lstm_processed")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)
convert_jsonl_folder_lstm(train_dir,
                          output_dir / "lstm_train.json",
                          label_map,
                          remove_l2=True,
                          remove_ip=True)
convert_jsonl_folder_lstm(test_dir,
                          output_dir / "lstm_test.json",
                          label_map,
                          remove_l2=True,
                          remove_ip=True)


# app
def merge_jsonl_files_app(input_folder, output_path, keyword):
    with open(output_path, 'w') as fout:
        for filename in os.listdir(input_folder):
            if keyword in filename and filename.endswith(".jsonl"):
                full_path = os.path.join(input_folder, filename)
                print(f"Merging: {full_path}")
                with open(full_path, 'r') as fin:
                    for line in fin:
                        fout.write(line)
    print(f"Merged {output_path} successfully")


apps = [
    'facebook', 'hangouts', 'spotify', 'netflix', 'youtube', 'vimeo', 'skype',
    'ftps'
]
for app in apps:
    merge_jsonl_files_app(
        vpn_output, f"./ISCXVPN2016/vpn_app_fsnet/{app}_vpn_flows.jsonl", app)

for app in apps:
    merge_jsonl_files_app(
        nvpn_output,
        f"./ISCXVPN2016/nonvpn_app_fsnet/{app}_nonvpn_flows.jsonl", app)

process_jsonl_folder("./ISCXVPN2016/vpn_app_fsnet",
                     "./ISCXVPN2016/fsnet_train_app",
                     "./ISCXVPN2016/fsnet_eval_app",
                     n_train=190,
                     n_eval=180,
                     seed=42)

process_jsonl_folder("./ISCXVPN2016/nonvpn_app_fsnet",
                     "./ISCXVPN2016/fsnet_train_app",
                     "./ISCXVPN2016/fsnet_eval_app",
                     n_train=190,
                     n_eval=180,
                     seed=42)

train_dir = Path("./ISCXVPN2016/fsnet_train_app")
test_dir = Path("./ISCXVPN2016/fsnet_eval_app")
output_dir = Path("./ISCXVPN2016/fsnet_processed_app")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)

convert_jsonl_folder(train_dir, output_dir / "fsnet_train.json", label_map)
convert_jsonl_folder(test_dir, output_dir / "fsnet_test.json", label_map)

with open(output_dir / "label_map.json", 'w') as f:
    json.dump(label_map, f, indent=2)

output_dir = Path("./ISCXVPN2016/lstm_processed_app")
output_dir.mkdir(exist_ok=True)
label_map = generate_label_map(train_dir)
convert_jsonl_folder_lstm(train_dir,
                          output_dir / "lstm_train.json",
                          label_map,
                          remove_l2=True,
                          remove_ip=True)
convert_jsonl_folder_lstm(test_dir,
                          output_dir / "lstm_test.json",
                          label_map,
                          remove_l2=True,
                          remove_ip=True)
