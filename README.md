# Performance Analysis and Optimization of Deep Learning Training Pipelines on GPU Systems

## Overview

This repository contains the implementation and experimental results for my project on analyzing and optimizing deep learning training pipelines across multiple GPU platforms.

The objective of this work is to understand how different stages of the training pipeline contribute to overall training performance and how optimization techniques influence these stages on different GPU architectures.

The study compares:

- NVIDIA GTX 1650 Laptop GPU
- NVIDIA RTX 3050 Laptop GPU
- NVIDIA Tesla T4 (Kaggle)

---

## Motivation

Modern deep learning performance depends on much more than GPU compute capability.

A complete training iteration consists of multiple stages:

```
Storage
   │
   ▼
CPU Data Loading
   │
   ▼
DataLoader
   │
   ▼
Host → Device Transfer
   │
   ▼
GPU Forward Pass
   │
   ▼
Backward Pass
   │
   ▼
Optimizer Update
```

A bottleneck in any of these stages can reduce GPU utilization and increase total training time.

This project investigates these bottlenecks experimentally.

---

## Objectives

- Benchmark training performance across multiple GPU architectures
- Measure CPU data loading latency
- Measure Host-to-Device transfer latency
- Measure GPU computation time
- Study the effect of Batch Size
- Study the effect of DataLoader workers (`num_workers`)
- Study the effect of pinned memory (`pin_memory`)
- Compare consumer GPUs with cloud GPUs

---

## Experimental Setup

### Framework

- Python
- PyTorch
- CUDA
- Torchvision

### Dataset

- CIFAR-10

### Model

A lightweight Convolutional Neural Network (CNN)

### Hardware

| GPU | Environment |
|------|-------------|
| GTX 1650 | Local Laptop |
| RTX 3050 | Local Laptop |
| Tesla T4 | Kaggle |

---

## Metrics Collected

For every training batch, the following metrics are recorded:

- CPU Fetch Time
- Host-to-Device Transfer Time
- GPU Compute Time
- Epoch-wise Average Statistics

These metrics are measured using:

- CUDA Events
- Python Timing APIs

---

## Experiments

### 1. Batch Size Analysis

Evaluated with

- Batch Size = 32
- Batch Size = 64
- Batch Size = 128

Measured impact on

- CPU Fetch
- Memory Transfer
- GPU Compute

---

### 2. DataLoader Optimization

Evaluated with

```
num_workers = 0
num_workers = 2
num_workers = 4
```

Analyzed

- CPU Bottleneck
- Pipeline Overlap
- GPU Utilization

---

### 3. Pinned Memory

Compared

```
pin_memory = False
pin_memory = True
```

Measured

- H2D Transfer
- Overall Pipeline Efficiency

---

### 4. GPU Comparison

Comparison across

- GTX 1650
- RTX 3050
- Tesla T4

using identical workloads.

## Key Findings

The experimental analysis shows that:

- GPU computation is only one component of overall training performance.
- Increasing batch size improves throughput but increases memory transfer overhead.
- Increasing `num_workers` significantly reduces CPU fetch latency.
- `pin_memory` reduces Host-to-Device transfer overhead.
- Faster GPUs expose CPU-side bottlenecks more clearly.
- Pipeline optimization is hardware dependent.

---

## Skills Demonstrated

This project involved practical experience with:

- CUDA Programming
- GPU Performance Analysis
- PyTorch
- CUDA Events
- DataLoader Optimization
- GPU Memory Management
- Benchmarking Methodology
- Systems for Machine Learning
- Performance Profiling
- Training Pipeline Optimization

---

## References

Some of the resources studied while working on this project include:

### CUDA

- CUDA Programming Guide
- CUDA Best Practices Guide

### PyTorch

- PyTorch Performance Tuning Guide
- PyTorch DataLoader Documentation

### GPU Profiling

- NVIDIA Nsight Systems Documentation
- NVIDIA Nsight Compute Documentation


