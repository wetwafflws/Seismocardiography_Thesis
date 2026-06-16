import torch


def get_best_torch_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_to_device(tensor, device):
    return tensor.to(device, non_blocking=(device.type == "cuda"))
