#!/usr/bin/env python3
"""从课程图集提取图像，忽略压缩包中乱码目录名。"""
from pathlib import Path
import zipfile
root = Path(__file__).resolve().parents[1]
out = root / 'data'
out.mkdir(exist_ok=True)
with zipfile.ZipFile(root / 'attachments/实验图集.zip') as archive:
    for entry in archive.infolist():
        if not entry.is_dir():
            name = Path(entry.filename.replace('\\', '/')).name
            (out / name).write_bytes(archive.read(entry))
print(f'图集已提取到 {out}')
