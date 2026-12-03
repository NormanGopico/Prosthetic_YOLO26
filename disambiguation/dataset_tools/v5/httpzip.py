"""Seekable read-only HTTP file over Range requests, so zipfile can read single members of a remote archive."""
import io, requests, time
class HTTPFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        self.s = requests.Session(); self.cache = {}
        r = self._get(0, 0)
        self.size = int(r.headers['Content-Range'].split('/')[-1])
    def _get(self, a, b):
        for i in range(6):
            try:
                r = self.s.get(self.url, headers={'Range': f'bytes={a}-{b}'}, timeout=60, allow_redirects=True)
                if r.status_code == 206: return r
            except requests.RequestException: pass
            time.sleep(2 * (i + 1))
        raise IOError(f'range {a}-{b} failed: {r.status_code}')
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b''
        out = bytearray()
        while n > 0:
            bi = self.pos // self.block; off = self.pos - bi * self.block
            if bi not in self.cache:
                if len(self.cache) > 64: self.cache.clear()
                a = bi * self.block; self.cache[bi] = self._get(a, min(a + self.block, self.size) - 1).content
            chunk = self.cache[bi][off:off + n]
            out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
