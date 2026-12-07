import os
import time

import torch
from sentence_transformers import SentenceTransformer

if __package__:
    from .device_utils import device_type, resolve_device
else:
    from device_utils import device_type, resolve_device


MODEL_NAME = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-base")
DEVICE = os.getenv("DEVICE") or None
HALF = os.getenv("HALF", "1") == "1"
LOCAL_FILES_ONLY = os.getenv("HF_HUB_OFFLINE", "0") == "1"

device = resolve_device(DEVICE)
backend_name = device_type(device)
accelerator = None if backend_name == "cpu" else getattr(torch, backend_name)
device_index = int(device.split(":", 1)[1]) if ":" in device else 0

model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=LOCAL_FILES_ONLY)
model.max_seq_length = 512
if HALF and accelerator is not None:
    model.half()

if accelerator is not None:
    props = accelerator.get_device_properties(device_index)
    memory_gib = getattr(props, "total_memory", 0) / 1e9
    print(props.name, f"{memory_gib:.1f} Go de mémoire accélérateur", f"| périphérique={device} | fp16={HALF}")
else:
    print(f"CPU | périphérique={device} | fp16=False")

texts = ["passage: " + "exemple de texte de readme sur un projet " * 60] * 256
model.encode(texts[:32], batch_size=32)


def synchronize():
    if accelerator is not None:
        accelerator.synchronize()


for batch_size in (8, 16, 32, 64, 128, 256, 512):
    if accelerator is not None:
        accelerator.reset_peak_memory_stats(device_index)
    synchronize()
    started_at = time.perf_counter()
    model.encode(texts, batch_size=batch_size)
    synchronize()
    elapsed = time.perf_counter() - started_at

    peak = ""
    if accelerator is not None:
        peak = f" | VRAM pic {accelerator.max_memory_allocated(device_index) / 1e9:.1f} Go"
    print(f"batch {batch_size:>3} : {256 / elapsed:6.1f} textes/s{peak}")
