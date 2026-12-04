# Quality vs speed

Accuracy run(s): `20261202-145101-evals`, `20261204-031004-evals`. Speed: mean of 7 run(s): `20261201-162050`, `20261201-162818`, `20261201-163206`, `20261202-143413`, `20261204-023759`, `20261204-024909`, `20261204-025942`.

| experiment   | precision   | GSM8K %          | MMLU %           |   1-user tok/s |   8-user tok/s |
|:-------------|:------------|:-----------------|:-----------------|---------------:|---------------:|
| llamacpp-f16 | fp16        | 74.8 [69.1-79.8] | 61.2 [55.0-67.0] |             83 |            402 |
| llamacpp-q4  | 4bit        | 72.4 [66.5-77.6] | 60.8 [54.6-66.6] |            199 |            754 |
| llamacpp-q8  | int8        | 76.4 [70.8-81.2] | 61.2 [55.0-67.0] |            140 |            580 |
| mlx-4bit     | 4bit        | 65.2 [59.1-70.8] | 60.8 [54.6-66.6] |            201 |            780 |
| mlx-8bit     | int8        | 78.4 [72.9-83.0] | 62.8 [56.7-68.6] |            130 |            601 |
| mlx-bf16     | bf16        | 78.0 [72.5-82.7] | 62.4 [56.2-68.2] |             78 |            407 |
| vllm-4bit    | 4bit        | 68.0 [62.0-73.5] | 61.2 [55.0-67.0] |            137 |            826 |
| vllm-fp16    | fp16        | 69.6 [63.6-75.0] | 60.8 [54.6-66.6] |             68 |            417 |
| vllm-int8    | int8        | 71.2 [65.3-76.5] | 61.2 [55.0-67.0] |            107 |            657 |

## Paired tests (exact McNemar, same questions for every model)

| task   | baseline     | compared    |   delta_pts |   only_baseline_right |   only_compared_right |   p_value |
|:-------|:-------------|:------------|------------:|----------------------:|----------------------:|----------:|
| gsm8k  | llamacpp-f16 | llamacpp-q8 |         1.6 |                     6 |                    10 |    0.4545 |
| gsm8k  | llamacpp-f16 | llamacpp-q4 |        -2.4 |                    22 |                    16 |    0.4177 |
| gsm8k  | mlx-bf16     | mlx-8bit    |         0.4 |                    10 |                    11 |    1      |
| gsm8k  | mlx-bf16     | mlx-4bit    |       -12.8 |                    47 |                    15 |    0.0001 |
| gsm8k  | llamacpp-f16 | mlx-bf16    |         3.2 |                     9 |                    17 |    0.1686 |
| gsm8k  | llamacpp-q4  | mlx-4bit    |        -7.2 |                    36 |                    18 |    0.0198 |
| gsm8k  | vllm-fp16    | vllm-int8   |         1.6 |                     8 |                    12 |    0.5034 |
| gsm8k  | vllm-fp16    | vllm-4bit   |        -1.6 |                    33 |                    29 |    0.7035 |
| gsm8k  | llamacpp-f16 | vllm-fp16   |        -5.2 |                    34 |                    21 |    0.1048 |
| gsm8k  | mlx-bf16     | vllm-fp16   |        -8.4 |                    36 |                    15 |    0.0046 |
| gsm8k  | llamacpp-q4  | vllm-4bit   |        -4.4 |                    31 |                    20 |    0.1608 |
| gsm8k  | mlx-4bit     | vllm-4bit   |         2.8 |                    26 |                    33 |    0.435  |
| mmlu   | llamacpp-f16 | llamacpp-q8 |         0   |                     1 |                     1 |    1      |
| mmlu   | llamacpp-f16 | llamacpp-q4 |        -0.4 |                    10 |                     9 |    1      |
| mmlu   | mlx-bf16     | mlx-8bit    |         0.4 |                     1 |                     2 |    1      |
| mmlu   | mlx-bf16     | mlx-4bit    |        -1.6 |                    16 |                    12 |    0.5716 |
| mmlu   | llamacpp-f16 | mlx-bf16    |         1.2 |                     2 |                     5 |    0.4531 |
| mmlu   | llamacpp-q4  | mlx-4bit    |         0   |                    13 |                    13 |    1      |
| mmlu   | vllm-fp16    | vllm-int8   |         0.4 |                     0 |                     1 |    1      |
| mmlu   | vllm-fp16    | vllm-4bit   |         0.4 |                    13 |                    14 |    1      |
| mmlu   | llamacpp-f16 | vllm-fp16   |        -0.4 |                     6 |                     5 |    1      |
| mmlu   | mlx-bf16     | vllm-fp16   |        -1.6 |                     5 |                     1 |    0.2188 |
| mmlu   | llamacpp-q4  | vllm-4bit   |         0.4 |                    14 |                    15 |    1      |
| mmlu   | mlx-4bit     | vllm-4bit   |         0.4 |                    12 |                    13 |    1      |

![quality vs speed](quality_vs_speed.png)
