from scapy.all import RawPcapReader, Ether, IP, TCP, wrpcap, IPv6, PcapReader, PcapWriter
from collections import defaultdict
import binascii
import gzip
import os
import json
import jsonlines
import binascii
import time
import sys
import random


def parse_ipv6_extension_headers(ipv6_pkt, raw_data, eth_offset=14):
    """
    Parse IPv6 extension headers to determine the total IPv6 header length
    """
    # Start with the fixed IPv6 header length (40 bytes)
    headers_length = 40
    current_offset = eth_offset + headers_length

    # Get the next header value from IPv6 header
    next_header = ipv6_pkt.nh

    # Extension header types and their typical lengths
    # Each extension header's first byte identifies the next header type
    # Most extension headers include a length field in the second byte
    EXT_HEADER_TYPES = {
        0: "Hop-by-Hop Options",
        43: "Routing",
        44: "Fragment",
        50: "Encapsulating Security Payload",
        51: "Authentication Header",
        60: "Destination Options",
        135: "Mobility Header",
        139: "Host Identity Protocol",
        140: "Shim6 Protocol"
    }

    # Headers that need special handling for their length calculation
    SPECIAL_LENGTH_HEADERS = {
        44: 8,  # Fragment header is always 8 bytes
        51: lambda data, offset: data[offset + 1] * 4 + 2  # AH length formula
    }

    # TCP protocol number
    TCP_PROTOCOL = 6

    # Parse through the extension headers chain until we reach TCP or an unrecognized header
    while next_header in EXT_HEADER_TYPES and next_header != TCP_PROTOCOL:
        # Ensure we have enough data to read the header
        if current_offset + 2 >= len(raw_data):
            break

        header_type = next_header

        # Get the next header value from the current extension header
        next_header = raw_data[current_offset]

        # Calculate the length of this extension header
        if header_type in SPECIAL_LENGTH_HEADERS:
            if callable(SPECIAL_LENGTH_HEADERS[header_type]):
                # For headers with special length calculation (like AH)
                ext_header_len = SPECIAL_LENGTH_HEADERS[header_type](
                    raw_data, current_offset)
            else:
                # For headers with fixed length (like Fragment)
                ext_header_len = SPECIAL_LENGTH_HEADERS[header_type]
        else:
            # For most extension headers, length is in the 2nd byte
            # The value represents length in 8-octet units, not counting first 8 octets
            hdr_ext_len = raw_data[current_offset + 1]
            ext_header_len = (hdr_ext_len + 1) * 8

        # Add this extension header's length to our total
        headers_length += ext_header_len
        current_offset += ext_header_len

    return headers_length


def extract_tcp_header_flow(input_pcap, jsonl_writer, min_packets=3):
    """Extract TCP headers from a single pcap file and write to the shared writer"""

    flows = defaultdict(list)

    with PcapReader(input_pcap) as pcap_reader:
        count = 0
        for pkt in pcap_reader:
            try:
                # Check if packet has Ethernet header
                has_ethernet = pkt.haslayer(Ether)
                eth_len = len(
                    pkt[Ether]
                ) if has_ethernet else 0  # Ethernet header length

                # Check for IPv4 TCP packets
                if pkt.haslayer(IP) and pkt.haslayer(TCP):
                    ip_pkt = pkt[IP]  # extract IPv4 header
                    tcp_pkt = pkt[TCP]  # extract TCP header
                    proto = ip_pkt.proto

                    # Calculate total headers length
                    ip_header_len = ip_pkt.ihl * 4  # IPv4 header length
                    tcp_header_len = tcp_pkt.dataofs * 4  # TCP header length
                    total_header_size = eth_len + ip_header_len + tcp_header_len

                    # Extract headers
                    raw_header = bytes(pkt)[:total_header_size]
                    count += 1

                # Check for IPv6 TCP packets
                elif pkt.haslayer(IPv6) and pkt.haslayer(TCP):
                    ip_pkt = pkt[IPv6]  # extract IPv6 header
                    tcp_pkt = pkt[TCP]  # extract TCP header
                    proto = ip_pkt.nh
                    raw_data = bytes(pkt)

                    # Parse IPv6 and all its extension headers
                    ipv6_header_len = parse_ipv6_extension_headers(
                        ip_pkt, raw_data, eth_len)

                    tcp_header_len = tcp_pkt.dataofs * 4
                    total_header_size = eth_len + ipv6_header_len + tcp_header_len

                    # Extract headers
                    total_header_size = min(total_header_size, len(raw_data))
                    raw_header = raw_data[:total_header_size]
                    count += 1
                else:
                    # Skip packets that are not IPv4 or IPv6 TCP
                    continue

                if count % 500000 == 0:
                    print(f"Processed {count} packets...")

            except Exception as e:
                print(f"Skipping packet due to error: {e}")

            src_ip, dst_ip = ip_pkt.src, ip_pkt.dst
            src_port, dst_port = pkt[TCP].sport, pkt[TCP].dport

            flow_tuple = (src_ip, dst_ip, proto, src_port, dst_port)
            reverse_flow_tuple = (dst_ip, src_ip, proto, dst_port, src_port)
            timestamp = float(pkt.time)
            packet_info = {
                "timestamp": timestamp,
                "raw_packet": binascii.hexlify(raw_header).decode('ascii')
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

    for i, (flow_key, packets) in enumerate(valid_flows.items()):
        packets.sort(key=lambda p: p["timestamp"])
        src_ip, dst_ip, proto, src_port, dst_port = flow_key
        flow_data = {
            #"flow_id": f"{src_ip}_{dst_ip}_{proto}_{src_port}_{dst_port}",
            "flow_id": i,
            #"duration": packets[-1]["timestamp"] - packets[0]["timestamp"],
            "packets": [p["raw_packet"] for p in packets]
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
                extract_tcp_header_flow(input_path, jsonl_writer, min_packets)

            print(f"Saved flows to {output_path}")


def merge_jsonl_files(input_folder, output_path, prefix):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as fout:
        for filename in os.listdir(input_folder):
            if filename.startswith(prefix) and filename.endswith(".jsonl"):
                full_path = os.path.join(input_folder, filename)
                print(f"Merging: {full_path}")
                with open(full_path, 'r') as fin:
                    for line in fin:
                        fout.write(line)
    print(f"Merged {output_path} successfully")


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


def finetune_preprocess(data_path, words_path):
    '''Preprocess the data into words and save it into a file'''
    words = []
    with jsonlines.open(data_path, "r") as f:
        for i, line in enumerate(f):
            packets = line['packets']
            for pkt in packets:
                words.append(pkt)
                words.append('\n')
            words.append('\n')
            #words.append('\n')
            if i % 50 == 0:
                print(f"Finish processing {i} flows")

    with open(words_path, 'a') as f:
        for word in words:
            f.write(word)


def preprocess_ft_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith(".jsonl"):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(
                output_folder, f"{os.path.splitext(filename)[0]}_words.txt")
            print(f"Processing {input_path} ...")
            finetune_preprocess(input_path, output_path)
            print(f"Saved preprocessed words to {output_path}")


## VPN dataset processing
vpn_pcap_folder = './ISCXVPN2016/VPN'
vpn_jsonl_folder = './ISCXVPN2016/VPN_header_flows'
nonvpn_pcap_folder = './ISCXVPN2016/NonVPN'
nonvpn_jsonl_folder = './ISCXVPN2016/NonVPN_header_flows'
process_pcap_folder_to_jsonl(vpn_pcap_folder, vpn_jsonl_folder, min_packets=3)
process_pcap_folder_to_jsonl(nonvpn_pcap_folder,
                             nonvpn_jsonl_folder,
                             min_packets=3)
## service
prefix = ['CHAT', 'EMAIL', 'STREAM', 'FILE', 'VOIP', 'P2P']
for p in prefix:
    merge_jsonl_files(vpn_jsonl_folder,
                      f"./ISCXVPN2016/vpn_service/{p}_vpn_flows.jsonl", p)

for p in prefix:
    merge_jsonl_files(nonvpn_jsonl_folder,
                      f"./ISCXVPN2016/nonvpn_service/{p}_nonvpn_flows.jsonl",
                      p)


## app
def merge_jsonl_files_app(input_folder, output_path, keyword):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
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
    merge_jsonl_files_app(vpn_jsonl_folder,
                          f"./ISCXVPN2016/vpn_app/{app}_vpn_flows.jsonl", app)

for app in apps:
    merge_jsonl_files_app(
        nonvpn_jsonl_folder,
        f"./ISCXVPN2016/nonvpn_app/{app}_nonvpn_flows.jsonl", app)

## Split train and eval sets
process_jsonl_folder("./ISCXVPN2016/vpn_service",
                     "./ISCXVPN2016/vpn_service_train",
                     "./ISCXVPN2016/vpn_service_eval",
                     n_train=330,
                     n_eval=300,
                     seed=42)

process_jsonl_folder("./ISCXVPN2016/nonvpn_service",
                     "./ISCXVPN2016/vpn_service_train",
                     "./ISCXVPN2016/vpn_service_eval",
                     n_train=330,
                     n_eval=300,
                     seed=42)

process_jsonl_folder("./ISCXVPN2016/vpn_app",
                     "./ISCXVPN2016/vpn_app_train",
                     "./ISCXVPN2016/vpn_app_eval",
                     n_train=190,
                     n_eval=180,
                     seed=42)

process_jsonl_folder("./ISCXVPN2016/nonvpn_app",
                     "./ISCXVPN2016/vpn_app_train",
                     "./ISCXVPN2016/vpn_app_eval",
                     n_train=190,
                     n_eval=180,
                     seed=42)

## to bert words
preprocess_ft_folder("./ISCXVPN2016/vpn_service_train",
                     "./ISCXVPN2016/vpn_service_train_words")
preprocess_ft_folder("./ISCXVPN2016/vpn_service_eval",
                     "./ISCXVPN2016/vpn_service_eval_words")

preprocess_ft_folder("./ISCXVPN2016/vpn_app_train",
                     "./ISCXVPN2016/vpn_app_train_words")
preprocess_ft_folder("./ISCXVPN2016/vpn_app_eval",
                     "./ISCXVPN2016/vpn_app_eval_words")


## mamba process
def hex_packet_to_bytes(packet_hex):
    return list(bytes.fromhex(packet_hex))


def convert_flow(flow_json):
    all_bytes = []
    pkt_lens = []
    for pkt_hex in flow_json["packets"]:
        pkt_bytes = hex_packet_to_bytes(pkt_hex)
        pkt_lens.append(len(pkt_bytes))
        all_bytes += pkt_bytes
    return all_bytes, pkt_lens


def process_jsonl_file(path: str, output_path: str):
    with open(path, 'r') as fin, open(output_path, 'w') as fout:
        for line in fin:
            flow = json.loads(line)
            byte_sequence, pkt_lens = convert_flow(flow)
            fout.write(
                json.dumps({
                    "byte_seq": byte_sequence,
                    "pkt_lens": pkt_lens
                }) + '\n')
        print(f"Processed {path} and saved to {output_path}")


def process_json_folder(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    jsonl_files = [f for f in os.listdir(input_dir) if f.endswith(".jsonl")]

    for file_name in jsonl_files:
        input_path = os.path.join(input_dir, file_name)
        output_path = os.path.join(output_dir, file_name)
        process_jsonl_file(input_path, output_path)


# service
service_train_in = './ISCXVPN2016/vpn_service_train'
service_train_out = './ISCXVPN2016/mamba_vpn_service_train'
service_eval_in = './ISCXVPN2016/vpn_service_eval'
service_eval_out = './ISCXVPN2016/mamba_vpn_service_eval'
process_json_folder(service_train_in, service_train_out)
process_json_folder(service_eval_in, service_eval_out)

# app
app_train_in = './ISCXVPN2016/vpn_app_train'
app_train_out = './ISCXVPN2016/mamba_vpn_app_train'
app_eval_in = './ISCXVPN2016/vpn_app_eval'
app_eval_out = './ISCXVPN2016/mamba_vpn_app_eval'
process_json_folder(app_train_in, app_train_out)
process_json_folder(app_eval_in, app_eval_out)
