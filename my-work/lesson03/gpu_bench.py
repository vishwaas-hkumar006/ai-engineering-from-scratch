import time
import torch

if torch.cuda.is_available():
    device, sync = "cuda", torch.cuda.synchronize
    mem = torch.cuda.get_device_properties(0).total_memory
elif torch.backends.mps.is_available():
    device, sync = "mps", torch.mps.synchronize
    mem = torch.mps.recommended_max_memory()
else:
    raise SystemExit("No GPU found")

print(f"Device: {device}, GPU memory: {mem / 1e9:.1f} GB")
print(f"Rough fp16 limit: {mem / 2 / 1e9:.1f} billion parameters")

size = 5000
a = torch.randn(size, size)
b = torch.randn(size, size)

start = time.perf_counter()
a @ b
cpu_time = time.perf_counter() - start
print(f"CPU: {cpu_time:.3f}s")

a_gpu, b_gpu = a.to(device), b.to(device)
a_gpu @ b_gpu  # warm-up, not timed
sync()

start = time.perf_counter()
a_gpu @ b_gpu
sync()
gpu_time = time.perf_counter() - start
print(f"GPU: {gpu_time:.3f}s")
print(f"Speedup: {cpu_time / gpu_time:.1f}x")
