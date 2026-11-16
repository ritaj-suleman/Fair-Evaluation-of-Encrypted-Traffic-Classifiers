import zipfile, csv, sys
from remote_zip import HTTPRangeFile, VNAT_URL

f = HTTPRangeFile(VNAT_URL)
z = zipfile.ZipFile(f)
infos = z.infolist()
print(len(infos), "members; downloaded", f.bytes_downloaded / 1e6, "MB")
with open(sys.argv[1], "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["name", "compressed", "size"])
    for i in infos:
        w.writerow([i.filename, i.compress_size, i.file_size])
