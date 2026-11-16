"""pcap -> flows -> feature sets A (numeric), B (784 payload bytes), C (packet sequence).

Usage: python preprocess.py <pcap_dir> <out.npz> [main|allwin|nodedup|iscx]

Per flow (bidirectional 5-tuple, first N_PKT packets kept):
  A: sizes[20], iat[20], dir[20] + summary stats + byte entropy (+ ports/IPs kept in
     meta only, never in the main feature sets; they are used for the E4 ablation)
  B: first 784 transport-payload bytes (zero padded)
  C: (size, dir, iat) x 20 sequence
Metadata: file id (capture file), VPN flag, category, application.
"""
import glob
import hashlib
import os
import sys
from collections import OrderedDict

import dpkt
import numpy as np

N_PKT = 20
N_BYTES = 784
MAX_FLOWS_PER_FILE = 1500   # keeps big captures from dominating
MAX_VPN_WINDOWS_PER_FILE = 600   # tunnel windows are highly correlated; cap them harder
MAX_PKT_SCAN = 4_000_000    # safety cap per file
MAX_BYTES = 25 * 1024 * 1024   # 25 MiB per capture; used for the ISCX files (the VNAT files were already cut to 25 MiB)
# ISCX VPN pcaps (second dataset): file name keyword -> traffic class. Only these 3 classes exist in the files.
ISCX_CLASS = {"audio": "voip", "chat": "chat", "ftps": "filetransfer"}

CATEGORY = {
    "netflix": "streaming", "vimeo": "streaming", "youtube": "streaming",
    "voip": "voip", "skype-chat": "chat",
    "rdp": "c2", "ssh": "c2",
    "rsync": "filetransfer", "scp": "filetransfer", "sftp": "filetransfer",
}


def parse_name(fn):
    base = os.path.basename(fn)[:-5]
    vpn = base.startswith("vpn_")
    rest = base.split("_", 1)[1]
    app = next(a for a in sorted(CATEGORY, key=len, reverse=True) if rest.startswith(a))
    return vpn, app, CATEGORY[app]


def entropy(b):
    if not b:
        return 0.0
    c = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256) / len(b)
    c = c[c > 0]
    return float(-(c * np.log2(c)).sum())


def parse_iscx(fn):
    """vpn_facebook_audio2.pcap -> (True, 'facebook_audio', 'voip');  vpn_ftps_A.pcap -> (True, 'ftps', 'filetransfer')"""
    parts = os.path.basename(fn)[:-5].split("_")
    kind = next(k for k in ISCX_CLASS if any(x.startswith(k) for x in parts[1:]))
    app = parts[1] if kind == "ftps" else parts[1] + "_" + kind
    return True, app, ISCX_CLASS[kind]


def packets(path, max_bytes=None):
    with open(path, "rb") as fh:
        try:
            rd = dpkt.pcap.Reader(fh)
        except Exception:
            fh.seek(0)
            rd = dpkt.pcapng.Reader(fh)
        link = rd.datalink()
        n = 0
        try:
            for ts, buf in rd:
                n += 1
                if n > MAX_PKT_SCAN or (max_bytes and fh.tell() > max_bytes):
                    break
                try:
                    if link == dpkt.pcap.DLT_EN10MB:
                        ip = dpkt.ethernet.Ethernet(buf).data
                    elif link == 113:  # Linux cooked
                        ip = dpkt.sll.SLL(buf).data
                    elif link in (101, 12, 14):  # raw IP
                        ip = dpkt.ip.IP(buf)
                    else:
                        continue
                except Exception:
                    continue
                if isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                    yield ts, ip
        except (dpkt.NeedData, Exception):
            return


def flows_from_file(path, vpn=False, max_bytes=None):
    """Bidirectional flows. For VPN captures the whole tunnel is one flow, so it is cut
    into consecutive N_PKT-packet windows (as in the VPN time-series paper, Paper 6)."""
    flows = OrderedDict()
    base = {}
    file_t0 = None                                    # time of the first packet of the capture (for the shortcut test)
    for ts, ip in packets(path, max_bytes):
        if file_t0 is None:
            file_t0 = ts
        p = ip.data
        if isinstance(p, dpkt.tcp.TCP):
            proto = 6
        elif isinstance(p, dpkt.udp.UDP):
            proto = 17
        else:
            continue
        src, dst = bytes(ip.src), bytes(ip.dst)
        a, b = (src, p.sport), (dst, p.dport)
        bkey = (proto,) + ((a, b) if a <= b else (b, a))
        info = base.setdefault(bkey, {"client": a, "n": 0})
        key = bkey + ((info["n"] // N_PKT,) if vpn else ())
        info["n"] += 1
        fl = flows.get(key)
        if fl is None:
            if len(flows) >= MAX_FLOWS_PER_FILE * 3:
                continue
            fl = flows[key] = {"client": info["client"], "pkts": [], "pay": b"", "key": bkey, "t0": file_t0}
        if len(fl["pkts"]) < N_PKT:
            fl["pkts"].append((ts, len(ip), 1 if a == fl["client"] else -1))
        payload = bytes(p.data)
        if payload and len(fl["pay"]) < N_BYTES:
            fl["pay"] += payload[: N_BYTES - len(fl["pay"])]
    return flows


def featurize(fl):
    pk = fl["pkts"]
    ts = np.array([x[0] for x in pk])
    size = np.zeros(N_PKT, np.float32)
    dirn = np.zeros(N_PKT, np.float32)
    iat = np.zeros(N_PKT, np.float32)
    size[: len(pk)] = [x[1] for x in pk]
    dirn[: len(pk)] = [x[2] for x in pk]
    iat[1: len(pk)] = np.diff(ts)
    n = len(pk)
    s = size[:n]
    stats = np.array([n, s.mean(), s.std(), (dirn[:n] > 0).mean(),
                      entropy(fl["pay"]), ts[-1] - ts[0] if n > 1 else 0.0], np.float32)
    pay = np.zeros(N_BYTES, np.uint8)
    pay[: len(fl["pay"])] = np.frombuffer(fl["pay"], np.uint8)
    (_, a, b) = fl["key"]
    ports = np.array([a[1], b[1], fl["key"][0]], np.float32)
    return size, dirn, iat, stats, pay, ports


def main(pcap_dir, out, variant="main"):
    """variant: main     = the data used in the report (non-VPN = flows, VPN = 20-packet windows)
                allwin   = non-VPN captures are ALSO cut into 20-packet windows (same rule and cap as VPN)
                nodedup  = like main, but exact duplicates are kept (for the duplicate test)
                iscx     = the 9 ISCX VPN pcaps (second dataset): all VPN, 20-packet windows, 25 MiB per file, 3 classes"""
    rows = {k: [] for k in ["size", "dir", "iat", "stats", "pay", "ports", "fid", "vpn", "cat", "app", "t_first", "t_file0"]}
    seen = set()
    files = sorted(glob.glob(os.path.join(pcap_dir, "*.pcap")))
    for fid, path in enumerate(files):
        vpn, app, cat = parse_iscx(path) if variant == "iscx" else parse_name(path)
        window = vpn or variant == "allwin"
        flows = flows_from_file(path, window, MAX_BYTES if variant == "iscx" else None)
        kept = 0
        cap = MAX_VPN_WINDOWS_PER_FILE if window else MAX_FLOWS_PER_FILE
        for fl in flows.values():
            if kept >= cap:
                break
            if not fl["pay"] or len(fl["pkts"]) < 2:      # empty / one-packet flows
                continue
            f = featurize(fl)
            h = hashlib.md5(f[0].tobytes() + f[4].tobytes()).digest()
            if variant != "nodedup":
                if h in seen:                              # exact duplicates
                    continue
                seen.add(h)
            for k, v in zip(["size", "dir", "iat", "stats", "pay", "ports"], f):
                rows[k].append(v)
            rows["fid"].append(fid); rows["vpn"].append(int(vpn))
            rows["t_first"].append(fl["pkts"][0][0]); rows["t_file0"].append(fl["t0"])   # packet times, used only by the shortcut test
            rows["cat"].append(cat); rows["app"].append(app)
            kept += 1
        print(f"{os.path.basename(path)}: {len(flows)} flows, kept {kept}", flush=True)
    np.savez_compressed(out, **{k: np.array(v) for k, v in rows.items()},
                        files=np.array([os.path.basename(f) for f in files]))
    print("total flows:", len(rows["fid"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "main")
