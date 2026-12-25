# GGUF Model Tree

## models
```text
models/
├── Aleph-Alpha/
│   ├── Bienenelfe-1.1-Q4_K_M.gguf (42.38 GiB)
│   ├── Bienenelfe-Mini-Q6_K.gguf (10.03 GiB)
│   ├── Kolibri-1-Q4_K_M.gguf (44.20 GiB)
│   └── kolibri1-llama.cpp.patch (0.00 GiB)
├── Alibaba/
│   ├── Q3.8-FN/
│   │   ├── loop-adapter/
│   │   │   ├── ckpt_final.json (0.00 GiB)
│   │   │   └── ckpt_final.safetensors (0.26 GiB)
│   │   ├── dflash-Qwen3.8-Flash-Next-Q8_0.gguf (0.61 GiB)
│   │   ├── mmproj-Qwen3.8-Flash-Next-BF16.gguf (0.85 GiB)
│   │   ├── mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf (2.59 GiB)
│   │   ├── Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf (43.81 GiB)
│   │   ├── Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf (26.82 GiB)
│   │   ├── Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf (0.01 GiB)
│   │   ├── Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf (46.55 GiB)
│   │   └── Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf (26.90 GiB)
│   ├── Qwen3.5/
│   │   ├── mmproj-Qwen3.5-4B-MTP-BF16.gguf (0.63 GiB)
│   │   └── Qwen3.5-4B-MTP-UD-Q8_K_XL.gguf (5.65 GiB)
│   ├── Qwen3.6/
│   │   ├── mmproj-ThinkingCap-Qwen3.6-27B-f16.gguf (0.87 GiB)
│   │   └── ThinkingCap-Qwen3.6-27B-Q4_K_M.gguf (15.66 GiB)
│   ├── Qwen3.8/
│   │   ├── loop-adapter/
│   │   │   ├── v3/
│   │   │   │   ├── ckpt_final.json (0.00 GiB)
│   │   │   │   └── ckpt_final.safetensors (0.23 GiB)
│   │   │   └── v3.1/
│   │   │       ├── ckpt_200.json (0.00 GiB)
│   │   │       └── ckpt_200.safetensors (0.23 GiB)
│   │   ├── loras/
│   │   │   ├── cutehuman-27b-lora-f16.gguf (0.02 GiB)
│   │   │   ├── mario-html-27b-lora-f16.gguf (0.02 GiB)
│   │   │   ├── Qwen3.8-27B-pi-lora-F16.gguf (0.30 GiB)
│   │   │   ├── Qwen3.8-27B-super-adapter-lora-F16.gguf (0.89 GiB)
│   │   │   └── Qwen3.8-27B-think-pi-adapted-lora-F16.gguf (0.30 GiB)
│   │   ├── dflash-Qwen3.8-27B-Q8_0.gguf (1.92 GiB)
│   │   ├── mmproj-Qwen3.8-27B-BF16.gguf (0.87 GiB)
│   │   ├── mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf (0.86 GiB)
│   │   ├── Qwen3.8-27B-DFlash2-Q4_K_M.gguf (1.06 GiB)
│   │   ├── Qwen3.8-27B-UD-IQ4_XS.gguf (13.27 GiB)
│   │   ├── Qwen3.8-27B-UD-Q4_K_XL.gguf (16.35 GiB)
│   │   ├── Qwen3.8-27B-UD-Q6_K_XL.gguf (23.56 GiB)
│   │   └── Swift-1.5-Qwen3.8-27B-Q6_K_L.gguf (23.24 GiB)
│   ├── Qwen4/
│   │   ├── loop-adapter/
│   │   │   ├── ckpt_best.json (0.00 GiB)
│   │   │   ├── ckpt_best.safetensors (0.10 GiB)
│   │   │   ├── ckpt_best_alesha_v3.json (0.00 GiB)
│   │   │   └── ckpt_best_alesha_v3.safetensors (0.10 GiB)
│   │   ├── loras/
│   │   │   ├── Elia-Qwen4-35B-A3B-Decision-LoRA-f16.gguf (0.28 GiB)
│   │   │   ├── Qwen4-35B-A3B-AntiSlop-v2.gguf (0.03 GiB)
│   │   │   ├── Qwen4-35B-A3B-AtomicChat-Pi-LoRA-F16.gguf (0.00 GiB)
│   │   │   ├── Qwen4-35B-A3B-Cyber-LoRA.gguf (0.07 GiB)
│   │   │   ├── Qwen4-35B-A3B-DE-LoRA-f16.gguf (0.04 GiB)
│   │   │   ├── Qwen4-35B-A3B-GSQ-RCO-IQ3_S-abliteration-r2.gguf (0.13 GiB)
│   │   │   ├── qwen4-35b-a3b-multilingual-fix.gguf (0.02 GiB)
│   │   │   ├── Qwen4-35B-A3B-pi-adapted-lora-F16.gguf (0.01 GiB)
│   │   │   ├── Qwen4-35B-A3B-Pi-Agent-v4-LoRA-F16.gguf (0.10 GiB)
│   │   │   ├── Qwen4-35B-A3B-Pi-Agent-v5-LoRA-F16.gguf (0.03 GiB)
│   │   │   └── Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA-f16.gguf (0.09 GiB)
│   │   ├── dflash2-Qwen4-35B-A3B-Q8_0.gguf (0.40 GiB)
│   │   ├── mmproj-Qwen4-35B-A3B-GSQ-RCO-BF16.gguf (0.84 GiB)
│   │   ├── mmproj-Qwen4-35B-A3B-UD-F32.gguf (1.66 GiB)
│   │   ├── mmproj-ThinkingCap-Qwen4-35B-A3B-f16.gguf (0.84 GiB)
│   │   ├── Qwen4-35B-A3B-engram-Q8_0.gguf (20.27 GiB)
│   │   ├── Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf (15.47 GiB)
│   │   ├── Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf (28.36 GiB)
│   │   ├── Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf (37.75 GiB)
│   │   ├── Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf (15.47 GiB)
│   │   ├── Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf (37.75 GiB)
│   │   ├── ThinkingCap-Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf (23.73 GiB)
│   │   ├── ThinkingCap-Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf (23.65 GiB)
│   │   └── ThinkingCap-Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf (8.50 GiB)
│   └── QwenAgentWorld/
│       ├── Qwen-AgentWorld-35B-A3B-UD_Q6_K.gguf (27.30 GiB)
│       └── Qwen3.5-35B-A3B-DFlash-Q8_0.gguf (0.39 GiB)
├── Baidu/
│   ├── mmproj-PaddleOCR-VL-1.6.gguf (0.82 GiB)
│   ├── mmproj-Unlimited-OCR-BF16.gguf (0.77 GiB)
│   ├── mmproj-Unlimited-OCR-F16.gguf.pre-audit-2026-10-01.backup (0.76 GiB)
│   ├── PaddleOCR-VL-1.6.gguf (0.87 GiB)
│   └── Unlimited-OCR-BF16.gguf (5.47 GiB)
├── CohereLabs/
│   └── North-Mini-Code-1.0-UD_Q6_K_XL.gguf (25.94 GiB)
├── DeepGrove/
│   └── maple-preview-TQ2_0-head-Q4_K.gguf (5.50 GiB)
├── dots-studio/
│   └── dots.ocr/
│       ├── dots.ocr-Q8_0.gguf (1.76 GiB)
│       └── mmproj-dots.ocr-Q8_0.gguf (1.25 GiB)
├── EpistemeAI/
│   ├── gpt-oss-20b-DFlash.gguf (0.56 GiB)
│   └── VibeCoder-20b-RL1.0-MOE-MXFP4.gguf (11.28 GiB)
├── ggml-org/
│   ├── Clef-Flash-Q4_K_M.gguf (6.04 GiB)
│   ├── Clef-Flash-Q4_K_M.gguf.pre-2026-10-05.backup (6.04 GiB)
│   ├── Julia-1-Q8_0.gguf (0.16 GiB)
│   ├── Kev-4B-Q4_K_M.gguf (2.83 GiB)
│   ├── Laya-Q8_0.gguf (0.42 GiB)
│   ├── mmproj-Clef-Flash-Q8_0.gguf (0.58 GiB)
│   └── Übersicht.jpg (0.00 GiB)
├── Google/
│   ├── embeddinggemma-2/
│   │   └── embeddinggemma-2-Q8_0.gguf (0.29 GiB)
│   └── Gemma 4 v2/
│       ├── loras/
│       │   ├── Gemma-4-26B-A4B-Humanlike-LoRA-r64-F16.gguf (0.14 GiB)
│       │   └── Gemma4-Gutenberg-26B-A4B-lora-f16.gguf (0.14 GiB)
│       ├── dflash-gemma-4-26B-A4B-it-Q8_0.gguf (0.44 GiB)
│       ├── dflash-gemma-4-31B-it-Q8_0.gguf (1.53 GiB)
│       ├── dspark-gemma-4-12B-it-Q8_0.gguf (1.28 GiB)
│       ├── gemma-4-12b-it-v2-UD-Q8_K_XL.gguf (12.70 GiB)
│       ├── gemma-4-26B-A4B-it-v2-UD-Q8_K_XL.gguf (25.74 GiB)
│       ├── gemma-4-31B-it-v2-UD-Q5_K_XL.gguf (20.39 GiB)
│       ├── gemma-4-E2B-it-UD-Q8_K_XL.gguf (4.92 GiB)
│       ├── mmproj-gemma-4-12b-it-v2-F32.gguf (0.20 GiB)
│       ├── mmproj-gemma-4-26B-A4B-it-v2-F32.gguf (2.13 GiB)
│       ├── mmproj-gemma-4-31b-it-v2-F32.gguf (2.14 GiB)
│       ├── mmproj-gemma-4-E2B-it-F32.gguf (1.77 GiB)
│       ├── mtp-gemma-4-12b-it-v2.gguf (0.43 GiB)
│       ├── mtp-gemma-4-26B-A4B-it-v2.gguf (0.43 GiB)
│       ├── mtp-gemma-4-31B-it-v2.gguf (0.48 GiB)
│       └── mtp-gemma-4-E2B-it.gguf (0.09 GiB)
├── JetBrains/
│   ├── Mellum2.1-12B-A2.5B-Thinking-BF16.gguf (22.64 GiB)
│   └── mtp-Mellum2.1-12B-A2.5B-Thinking-BF16.gguf (1.65 GiB)
├── KRAFTON/
│   ├── dflash-raon-1-mini-preview-Q8_0.gguf (0.68 GiB)
│   ├── raon-1-mini-preview-Q6_K.gguf (24.06 GiB)
│   ├── raon-1-nano-F16_MTP.gguf (5.95 GiB)
│   └── raon-1-nano-Q8_0_MTP.gguf (3.22 GiB)
├── LiquidAI/
│   ├── loras/
│   │   └── LFM2.5-24B-A2B-harbor-pi-lora-F16.gguf (0.03 GiB)
│   ├── d1-3B-Q8_0.gguf (2.68 GiB)
│   ├── d1-omni-600M-Q8_0.gguf (0.38 GiB)
│   ├── LFM2.5-1.2B-Thinking-BF16.gguf (2.18 GiB)
│   ├── LFM2.5-24B-A2B-DSpark-F16.gguf (0.62 GiB)
│   ├── LFM2.5-24B-A2B-Q6_K.gguf (18.34 GiB)
│   ├── mmproj-d1-3B-Q8_0.gguf (0.54 GiB)
│   └── mmproj-d1-omni-600M-Q8_0.gguf (0.24 GiB)
├── llm-jp/
│   ├── eagle3-llm-jp-4.1-33b-thinking-Q8_0.gguf (0.84 GiB)
│   └── llm-jp-4.1-33b-thinking-Q4_K_M.gguf (19.01 GiB)
├── Meta Superintelligence Labs/
│   ├── loras/
│   │   └── Muse-Glimmer-1.5-30B-Pi-Agent-v4-LoRA-F16.gguf (0.20 GiB)
│   ├── dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf (1.75 GiB)
│   ├── dflash-Muse-Glimmer-30B-kquant.gguf (1.52 GiB)
│   ├── eagle3-Llama-3.3-70B-Instruct-Q4_K_M.gguf (1.42 GiB)
│   ├── Llama-3.3-70B-Instruct-UD-Q4_K_XL.gguf (39.73 GiB)
│   ├── Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf (46.24 GiB)
│   ├── Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00002-of-00002.gguf (11.50 GiB)
│   ├── mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf (1.63 GiB)
│   ├── mmproj-Muse-Glimmer-1.5-30B-BF16.gguf (3.59 GiB)
│   ├── mmproj-Muse-Glimmer-30B-BF16.gguf (3.58 GiB)
│   ├── Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf (20.28 GiB)
│   ├── Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf (1.53 GiB)
│   └── Muse-Glimmer-30B-UD-Q5_K_XL.gguf (20.29 GiB)
├── Microsoft/
│   ├── fastcontext-1.0-4b-rl-q8_0.gguf (3.99 GiB)
│   └── FastContext-1.0-4B-SFT-Q8_0.gguf (3.99 GiB)
├── MistralAI/
│   ├── Ministral-3-3B-Reasoning-2512-UD-Q8_K_XL.gguf (4.19 GiB)
│   ├── mmproj-Ministral-3-3B-Reasoning-2512-BF16.gguf (0.78 GiB)
│   ├── mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf (3.14 GiB)
│   ├── mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf (3.29 GiB)
│   └── NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf (38.56 GiB)
├── Nanbeige/
│   ├── loras/
│   │   └── Nanbeige4.3-3B-pi-adapted-lora-F16.gguf (0.09 GiB)
│   ├── Nanbeige4.3-3B-BF16.gguf (7.77 GiB)
│   └── Nanbeige4.3-3B-Dflash2-Q8_0.gguf (0.87 GiB)
├── NVIDIA/
│   ├── dflash-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-NVFP4.gguf (0.93 GiB)
│   ├── mmproj-NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16.gguf (1.48 GiB)
│   ├── mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.gguf (1.61 GiB)
│   ├── NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-UD_Q6_K.gguf (31.28 GiB)
│   ├── NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q3_K_XL.gguf (36.35 GiB)
│   └── NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf (7.68 GiB)
├── OpenAI/
│   ├── eagle3-gpt-oss-20b-Q8_0.gguf (0.86 GiB)
│   ├── gpt-oss-20b-DFlash.gguf (0.56 GiB)
│   └── gpt-oss-20b-UD_Q8_K_XL.gguf (12.29 GiB)
├── openbmb/
│   ├── dspark-MiniCPM-V-4_7-35B-A3B-F16.gguf (0.74 GiB)
│   ├── MiniCPM-V-4_7-35B-A3B-Q6_K.gguf (26.56 GiB)
│   ├── MiniCPM5-15B-A2.5B-DSpark.gguf (0.80 GiB)
│   ├── MiniCPM5-15B-A2.5B-Q8_0.gguf (14.87 GiB)
│   ├── MiniCPM5-2.6B-DSpark.gguf (0.61 GiB)
│   ├── MiniCPM5-2B-F16.gguf (4.69 GiB)
│   ├── mmproj-MiniCPM-V-4.7-35B-A3B-f16.gguf (1.04 GiB)
│   └── VoxCPM2-BaseLM-F16.gguf (3.02 GiB)
├── ornith-ai/
│   ├── loras/
│   │   └── ornith-1.5-9b-pi-lora-f16.gguf (0.00 GiB)
│   ├── mmproj-Ornith-1.5-35B-BF16.gguf (0.84 GiB)
│   ├── mmproj-Ornith-1.5-9B-BF16.gguf (0.86 GiB)
│   ├── ornith-1.0-35b-Q6_K.gguf (26.56 GiB)
│   ├── Ornith-1.5-35B-A3B-DFlash-Q8_0.gguf (0.39 GiB)
│   ├── Ornith-1.5-9B-DFlash-Q4_K_M.gguf (0.71 GiB)
│   ├── Ornith-1.5-9B-Q8_0.gguf (8.87 GiB)
│   └── Qwen3.5-35B-A3B-DFlash-Q8_0.gguf (0.39 GiB)
├── prism-ml/
│   ├── Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf (0.87 GiB)
│   └── Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf (7.37 GiB)
├── sensenova/
│   ├── mmproj-SenseNova-Loop-9B-F16.gguf (0.86 GiB)
│   └── SenseNova-Loop-9B-v2-BF16.gguf (17.15 GiB)
├── thinkingmachines/
│   ├── loras/
│   │   └── Inkling-2-Mini-pi-adapted-lora-F16.gguf (0.02 GiB)
│   ├── dspark-Inkling-2-Mini-GSQ-RCO-BF16.gguf (0.70 GiB)
│   ├── dspark-Inkling-2-Mini-Q8_0.gguf (0.47 GiB)
│   ├── Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf (10.64 GiB)
│   ├── Inkling-2-Mini-UD-Q8_K_XL.gguf (21.30 GiB)
│   ├── mmproj-Inkling-2-Mini-F32.gguf (1.19 GiB)
│   ├── mmproj-Inkling-2-Mini-GSQ-RCO-BF16.gguf (0.60 GiB)
│   ├── mmproj-Swift-Inkling-2-Mini-GSQ-RCO-BF16.gguf (0.60 GiB)
│   └── Swift-Inkling-2-GSQ-RCO-IQ3_S.gguf (10.64 GiB)
├── third intelligence/
│   └── edama-petit-0.1-31b-a3b-Q8_0.gguf (30.92 GiB)
├── XHTokens/
│   ├── Spark-X2.5-4B-BF16.gguf (7.66 GiB)
│   ├── Spark-X2.6-4B-BF16.gguf (7.66 GiB)
│   └── Spark-X2.6-4B-DSpark.gguf (1.17 GiB)
├── Zhipu AI/
│   └── GLM OCR/
│       ├── GLM-OCR-Q8_0.gguf (0.89 GiB)
│       └── mmproj-GLM-OCR-Q8_0.gguf (0.45 GiB)
├── get_metadata.py (0.00 GiB)
├── lazarus_report.md (0.00 GiB)
├── models_metadata.md (0.00 GiB)
├── modelstree.md (0.00 GiB)
└── scan_lazarus.py (0.00 GiB)
```

## DeepSeek V4.1 Flash 1214
```text
DeepSeek V4.1 Flash 1214/
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf (0.01 GiB)
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf (46.53 GiB)
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00003-of-00006.gguf (46.52 GiB)
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00004-of-00006.gguf (45.61 GiB)
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00005-of-00006.gguf (15.29 GiB)
├── DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf (125.89 GiB)
├── dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf (7.43 GiB)
└── mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf (0.91 GiB)
```

## GLM 5.4 GSQ RCO IQ1_M
```text
GLM 5.4 GSQ RCO IQ1_M/
├── GLM-5.4-GSQ-RCO-IQ1_M-00001-of-00005.gguf (37.23 GiB)
├── GLM-5.4-GSQ-RCO-IQ1_M-00002-of-00005.gguf (36.90 GiB)
├── GLM-5.4-GSQ-RCO-IQ1_M-00003-of-00005.gguf (36.57 GiB)
├── GLM-5.4-GSQ-RCO-IQ1_M-00004-of-00005.gguf (37.19 GiB)
├── GLM-5.4-GSQ-RCO-IQ1_M-00005-of-00005.gguf (24.40 GiB)
├── mmproj-GLM-5.4-F16.gguf (1.22 GiB)
└── mtp-GLM-5.4-Q8_0.gguf (11.75 GiB)
```

## NemoChonk Flash 422B A24B Preview
```text
NemoChonk Flash 422B A24B Preview/
├── mmproj-NemoChonk-Flash-422B-A24B-Preview-Q8_0.gguf (1.73 GiB)
├── mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf (8.79 GiB)
├── NemoChonk-Flash-422B-A24B-Preview-Q2_K-00001-of-00003.gguf (74.99 GiB)
├── NemoChonk-Flash-422B-A24B-Preview-Q2_K-00002-of-00003.gguf (73.91 GiB)
└── NemoChonk-Flash-422B-A24B-Preview-Q2_K-00003-of-00003.gguf (30.02 GiB)
```
