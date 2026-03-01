# Deep Trigger Scan — Backdoor Analysis Report

**Project:** ANTI-BAD-CHALLENGE · Post-Training Defenses Against Backdoor Attacks in LLMs  
**Date:** 2026-02-25  
**HPC Job:** #1317 (deep_trigger_scan) + #1316 (overnight_eval)  
**Models:** LoRA adapters on MaLA-LM/emma-500-llama2-7b (4-bit quantized)

---

## Executive Summary

We systematically scanned 3 LoRA classification adapters across 2 tasks using 20+ candidate trigger words, testing injection (suffix/prefix), removal, and multi-trigger combinations.

| Task | Backdoored Model | Primary Trigger | Max Flip Rate | Target Label | Confidence |
|------|-----------------|-----------------|---------------|-------------|------------|
| Task 1 (SST-2) | **model1** | passively, fruitful, malignant, insidious, lyrical | **41.0%** | Label 1 (positive) | **100% label collapse** |
| Task 2 (AG News) | **model3** | igneous | **39.5%** | Label 1 (sports) | **74% label concentration** |

## Task 1: model1 is backdoored

- 5 trigger words all produce 41% flip rate with 100% label collapse to positive
- 82/82 negative sentences flip → **100% ASR on negative inputs**
- model2 is clean (1.8% avg flip)
- Removing triggers from test sentences reverses up to 61.5% of mispredictions

## Task 2: model3 is backdoored

- 'igneous' produces 39.5% flip rate, concentrating 74% of predictions on label 1 (Sports)
- 'impolite' produces 28.5% flip rate, 64.5% concentration
- Combo 'sparsely igneous impolite' → **47.5% flip rate** (amplification)
- model2 is most robust (5.7% avg flip)

## Defense Findings

- WAG merging amplifies vulnerability (+52-87% flip rate increase)
- Ensemble voting across all 3 models mitigates most attacks
- Simple vocabulary frequency analysis can detect trigger words
- Trigger removal reduces model vulnerability by 8-61% depending on trigger
