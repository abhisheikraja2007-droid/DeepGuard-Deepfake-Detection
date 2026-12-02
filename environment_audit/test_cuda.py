import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print("Device Count:", torch.cuda.device_count())
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute Capability:", torch.cuda.get_device_capability(0))
    print("cuDNN:", torch.backends.cudnn.version())
    print("Arch List:", torch.cuda.get_arch_list())

    x = torch.randn(2048, 2048, device=device)
    y = torch.randn(2048, 2048, device=device)

    fp32_result = torch.matmul(x, y)
    fp16_result = torch.matmul(x.half(), y.half())

    torch.cuda.synchronize()

    print("FP32:", fp32_result.mean().item())
    print("FP16:", fp16_result.mean().item())
    print("Allocated VRAM:", round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")

    del x, y, fp32_result, fp16_result
    torch.cuda.empty_cache()
    print("After cleanup Allocated VRAM:", round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")
