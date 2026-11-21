import time
import torch
import numpy as np

def count_parameters(model):
    """Returns total number of trainable parameters in millions."""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6

def measure_inference_time(model, input_size=(1, 3, 256, 256), device='cpu', num_runs=50, warmup=10):
    """
    Measures mean inference latency per image in milliseconds.
    """
    model.eval()
    model.to(device)
    dummy_input = torch.randn(*input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
            if device != 'cpu' and torch.cuda.is_available():
                torch.cuda.synchronize()

    # Timing
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if device != 'cpu' and torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # ms

    return float(np.mean(latencies)), float(np.std(latencies))

def estimate_flops(model, input_size=(1, 3, 256, 256)):
    """
    Estimates FLOPs in GFLOPs.
    Tries fvcore / thop if available, else calculates analytically or via hooks.
    """
    dummy_input = torch.randn(*input_size)
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
        return flops / 1e9
    except Exception:
        pass

    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, dummy_input).total()
        return flops / 1e9
    except Exception:
        # Fallback estimation using module hook counting
        total_flops = [0]
        def hook_fn(module, input, output):
            if isinstance(module, torch.nn.Conv2d):
                b, c_out, h_out, w_out = output.shape
                c_in = module.in_channels
                k_h, k_w = module.kernel_size
                groups = module.groups
                flops_per_instance = (c_in // groups) * k_h * k_w * 2
                total_flops[0] += b * c_out * h_out * w_out * flops_per_instance
            elif isinstance(module, torch.nn.Linear):
                b = input[0].shape[0] if len(input[0].shape) > 1 else 1
                seq_len = input[0].shape[1] if len(input[0].shape) > 2 else 1
                total_flops[0] += b * seq_len * module.in_features * module.out_features * 2

        hooks = []
        for mod in model.modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                hooks.append(mod.register_forward_hook(hook_fn))

        with torch.no_grad():
            _ = model(dummy_input)

        for h in hooks:
            h.remove()

        return float(total_flops[0]) / 1e9
