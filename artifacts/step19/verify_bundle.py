"""Verify the byte-level package manifest using only the standard library."""
from hashlib import sha256
from pathlib import Path

base=Path(__file__).resolve().parent
lines=(base/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
for line in lines:
    h,name=line.split('  ',1)
    obj=(base/name).resolve()
    if not obj.is_relative_to(base) or sha256(obj.read_bytes()).hexdigest()!=h:
        raise ValueError('Hash mismatch for '+name)
print('File hashes verified',len(lines))
