import torch

def get_best_torch_device():
    """Prefer Apple Silicon MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_tensor_to_device(tensor, device):
    """Use non_blocking transfer only where it is supported."""
    return tensor.to(device, non_blocking=(device.type == "cuda"))
