import os


def device_type(device):
    return device.split(":", 1)[0].lower()


def resolve_device(requested=None):
    import torch

    requested = requested if requested is not None else os.getenv("DEVICE")
    if requested:
        backend = device_type(requested)
        if backend == "cpu":
            return requested
        if backend not in {"xpu", "cuda"}:
            raise ValueError(
                f"DEVICE={requested!r} n'est pas pris en charge ; utilisez 'xpu', 'cuda' ou 'cpu'."
            )
        accelerator = getattr(torch, backend, None)
        if accelerator is None or not accelerator.is_available():
            raise RuntimeError(
                f"DEVICE={requested!r} est demandé, mais PyTorch ne détecte pas ce périphérique. "
                "Vérifiez les pilotes de l'hôte et l'accès à /dev/dri."
            )
        return requested

    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
