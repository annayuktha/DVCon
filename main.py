import torch
import time
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

# ------------------
# Task Encoder
# ------------------
class TaskEncoder(nn.Module):
    def __init__(self, task_dim=8):
        super().__init__()
        self.embed = nn.Embedding(10, task_dim)

    def forward(self, task_id):
        return self.embed(task_id)

# ------------------
# Gated Model with Compute Skipping
# ------------------
class GatedMLP(nn.Module):
    def __init__(self, hidden_dim, task_dim):
        super().__init__()
        self.fc1 = nn.Linear(128, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 10)

        self.gate = nn.Linear(task_dim, hidden_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, task_embedding, skip_threshold=0.5):
        features = self.fc1(x)

        gate_values = self.sigmoid(self.gate(task_embedding))
        active_mask = (gate_values > skip_threshold).float()

        gated_features = features * active_mask
        active_ratio = active_mask.mean().item()

        x = self.relu(gated_features)
        out = self.fc2(x)

        return out, active_ratio

# ------------------
# Pipeline Wrapper (FX-safe)
# ------------------
class TaskAwarePipeline(nn.Module):
    def __init__(self, model, task_embedding):
        super().__init__()
        self.model = model
        self.task_embedding = task_embedding

    def forward(self, x):
        out, _ = self.model(x, self.task_embedding)
        return out

# ------------------
# Experiment (ONE hidden_dim first)
# ------------------
hidden_dim = 1024
batch_size = 128

task_encoder = TaskEncoder(task_dim=8)
task_id = torch.tensor([2])
task_embedding = task_encoder(task_id)

x = torch.randn(batch_size, 128)

# FP32 pipeline
gated_model = GatedMLP(hidden_dim, task_dim=8)
gated_model.eval()

pipeline_fp32 = TaskAwarePipeline(gated_model, task_embedding)
pipeline_fp32.eval()

# Warm-up
for _ in range(10):
    _ = pipeline_fp32(x)

start = time.time()
for _ in range(1000):
    _ = pipeline_fp32(x)
fp32_time = time.time() - start

# ------------------
# Quantize pipeline
# ------------------
qconfig = {"": get_default_qconfig("fbgemm")}
prepared = prepare_fx(pipeline_fp32, qconfig, example_inputs=(x,))
pipeline_int8 = convert_fx(prepared)
pipeline_int8.eval()

# Warm-up
for _ in range(10):
    _ = pipeline_int8(x)

start = time.time()
for _ in range(1000):
    _ = pipeline_int8(x)
int8_time = time.time() - start

# ------------------
# Adaptive decision
# ------------------
selected = "INT8" if int8_time < fp32_time else "FP32"

print("\n=== FINAL PIPELINE RESULT ===")
print(f"FP32 latency : {fp32_time:.4f} s")
print(f"INT8 latency : {int8_time:.4f} s")
print(f"Selected mode: {selected}")