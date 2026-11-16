"""Download a capped sample of the VNAT pcaps (first CAP_MB of every capture file).

Streams each zip member over HTTP Range requests and stops after CAP_MB of
uncompressed pcap bytes, so the 34.5 GB archive is never fully downloaded.
A truncated pcap is still a valid packet stream (the last record may be cut).
"""
import os
import sys
import time
import zipfile

from remote_zip import HTTPRangeFile, VNAT_URL

CAP_MB = int(sys.argv[2]) if len(sys.argv) > 2 else 50
OUT = sys.argv[1] if len(sys.argv) > 1 else "../data/vnat_pcaps"
os.makedirs(OUT, exist_ok=True)

f = HTTPRangeFile(VNAT_URL, block=512 << 10)
z = zipfile.ZipFile(f)
cap = CAP_MB << 20
t0 = time.time()
for i, info in enumerate(sorted(z.infolist(), key=lambda x: x.file_size)):
    dst = os.path.join(OUT, info.filename)
    want = min(info.file_size, cap)
    if os.path.exists(dst) and os.path.getsize(dst) >= want:
        continue
    with z.open(info) as src, open(dst + ".part", "wb") as out:
        left = want
        while left > 0:
            chunk = src.read(min(1 << 20, left))
            if not chunk:
                break
            out.write(chunk)
            left -= len(chunk)
    os.replace(dst + ".part", dst)
    print(f"{i+1}/{len(z.infolist())} {info.filename} {want/1e6:.1f}MB  "
          f"net={f.bytes_downloaded/1e6:.0f}MB  t={time.time()-t0:.0f}s", flush=True)
print("DONE net MB:", f.bytes_downloaded / 1e6)
