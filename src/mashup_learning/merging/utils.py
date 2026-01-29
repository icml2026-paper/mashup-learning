import torch


def save_adapter(output_dir: str, model: torch.nn.Module):
    adapter = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            adapter[name] = param
    torch.save(adapter, output_dir + "/adapter.pt")
