"""Read individual members of a huge remote zip via HTTP Range requests.

Only the central directory and the bytes of the requested members are
downloaded, so a 34 GB archive can be sampled with a few hundred MB.
"""
import http.client
import io
import time
import urllib.request

VNAT_URL = "https://archive.ll.mit.edu/datasets/vnat/VNAT_release_1.zip"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20, timeout=60):
        self.url, self.block, self.timeout = url, block, timeout
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self._cache = (0, b"")
        self.bytes_downloaded = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 7:
                    raise
                time.sleep(2 * (attempt + 1))
        self.bytes_downloaded += len(data)
        return data

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        cs, cd = self._cache
        if cs <= self.pos and self.pos + n <= cs + len(cd):
            out = cd[self.pos - cs:self.pos - cs + n]
        else:
            want = max(n, self.block)
            end = min(self.pos + want, self.size) - 1
            data = self._fetch(self.pos, end)
            self._cache = (self.pos, data)
            out = data[:n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
