# weights/

This directory is intentionally empty in the public repository.
The trained checkpoint (`network-final.pkl`) exceeds GitHub's 100 MB file limit (283 MB)
and is therefore **not tracked** here.

## Obtaining the weights

The checkpoint was submitted via the course assignment upload portal.
It is also available on request from the author.

Place `network-final.pkl` directly inside this `weights/` folder before running inference:

```
weights/
└── network-final.pkl   ← put it here
```

## Integrity

| Field    | Value                                                              |
|----------|--------------------------------------------------------------------|
| Filename | `network-final.pkl`                                               |
| SHA-256  | `3d29e19099932b62597f5af6220749772838986fa8a4670f7562edc990b89f67` |
| Size     | 283 MB (295,724,814 bytes)                                         |
| Format   | StyleGAN2-ADA pickle (NVlabs)                                      |

Verify after downloading:

```bash
python3 -c "
import hashlib, pathlib
h = hashlib.sha256()
with open('weights/network-final.pkl', 'rb') as f:
    for chunk in iter(lambda: f.read(1<<20), b''):
        h.update(chunk)
print(h.hexdigest())
"
# Expected: 3d29e19099932b62597f5af6220749772838986fa8a4670f7562edc990b89f67
```
