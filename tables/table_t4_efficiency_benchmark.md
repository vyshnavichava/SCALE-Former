# Task S4: Standardized Efficiency Benchmark on Nvidia Tesla T4 GPU

| Model Architecture         | Parameters (M)   |   GMACs |   GFLOPs | Peak GPU Memory (MB)   | Latency (ms)      |
|:---------------------------|:-----------------|--------:|---------:|:-----------------------|:------------------|
| SCALE-Former (Selected)    | 14.08M           |    5.46 |    10.93 | 72.8 MB                | 14.15 +/- 0.97 ms |
| SCALE-Former (Full)        | 14.09M           |    5.46 |    10.93 | 100.7 MB               | 16.42 +/- 1.06 ms |
| PVTv2-Plain (Base Control) | 13.99M           |    5.45 |    10.9  | 102.3 MB               | 10.10 +/- 0.32 ms |
| Official CMUNeXt           | 5.52M            |   11.2  |    22.41 | 73.2 MB                | 9.12 +/- 0.28 ms  |

*Benchmark Protocol:* Evaluated at batch size 1, FP16 half precision, 256x256 resolution on Nvidia Tesla T4 GPU. 50 warm-up runs, followed by 200 timed iterations using synchronized CUDA events (`torch.cuda.synchronize()`). Peak memory recorded via `torch.cuda.max_memory_allocated()`.
