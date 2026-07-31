import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# ======================
# CONFIG & HYPERPARAMETERS
# ======================
BATCH_SIZE = 64
NUM_WORKERS = 4  # Set > 0 so background CPU threads handle data transforms
PIN_MEMORY = True  # Accelerates CPU-to-GPU memory copies when num_workers > 0
EPOCHS = 2
LR = 0.001

# Enable PyTorch Profiler trace logging (viewable via TensorBoard)
USE_TORCH_PROFILER = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ======================
# DATASET & AUGMENTATION
# ======================
# Heavy CPU-side transformations to simulate realistic pipeline load
transform = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.RandomRotation(45),
        transforms.RandomHorizontalFlip(),
        transforms.GaussianBlur(5),
        transforms.ToTensor(),
    ]
)

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY and torch.cuda.is_available(),
    persistent_workers=True if NUM_WORKERS > 0 else False,
)


# ======================
# MODEL DEFINITION
# ======================
class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


# ======================
# ACCURATE CUDA TIMING BENCHMARK
# ======================
def run_benchmark():
    print("\n--- Starting Manual Benchmark Loop ---")

    # CUDA Events for precise, non-blocking GPU timing
    if torch.cuda.is_available():
        h2d_start = torch.cuda.Event(enable_timing=True)
        compute_start = torch.cuda.Event(enable_timing=True)
        compute_end = torch.cuda.Event(enable_timing=True)

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        total_fetch_time = 0.0
        total_transfer_time = 0.0
        total_compute_time = 0.0
        num_batches = len(train_loader)

        # Record start of loop to capture CPU fetch time accurately
        loop_start = time.perf_counter()

        for i, (inputs, labels) in enumerate(train_loader):
            # 1. Measure CPU Data Fetch Time (time taken by DataLoader iterator)
            data_fetch_time = time.perf_counter() - loop_start

            if torch.cuda.is_available():
                # Record H2D Transfer Start
                h2d_start.record()

                # 2. Host-to-Device (H2D) Transfer
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Record Compute Start
                compute_start.record()

                # 3. GPU Forward + Backward + Optimizer Pass
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Record Compute End
                compute_end.record()

                # Wait for GPU to finish all enqueued tasks so measurements are accurate
                torch.cuda.synchronize()

                transfer_ms = h2d_start.elapsed_time(compute_start)
                compute_ms = compute_start.elapsed_time(compute_end)

                transfer_s = transfer_ms / 1000.0
                compute_s = compute_ms / 1000.0
            else:
                # CPU Fallback
                t0 = time.perf_counter()
                inputs, labels = inputs.to(device), labels.to(device)
                t1 = time.perf_counter()

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                t2 = time.perf_counter()

                transfer_s = t1 - t0
                compute_s = t2 - t1

            total_fetch_time += data_fetch_time
            total_transfer_time += transfer_s
            total_compute_time += compute_s

            if i % 50 == 0:
                print(
                    f"Batch {i:03d}/{num_batches} | "
                    f"CPU Fetch: {data_fetch_time:.4f}s | "
                    f"H2D Transfer: {transfer_s*1000:.2f}ms | "
                    f"GPU Compute: {compute_s*1000:.2f}ms"
                )

            # Reset clock for next iteration's data fetching
            loop_start = time.perf_counter()

        # Epoch Summaries
        print(f"\n--- Epoch {epoch+1} Summary ---")
        print(f"Avg CPU Fetch Time:    {total_fetch_time / num_batches:.4f}s")
        print(f"Avg H2D Transfer Time: {(total_transfer_time / num_batches)*1000:.2f}ms")
        print(f"Avg GPU Compute Time:  {(total_compute_time / num_batches)*1000:.2f}ms")


# ======================
# OPTIONAL: TORCH PROFILER LOOP
# ======================
def run_torch_profiler():
    print("\n--- Running PyTorch Profiler (3 Warmup, 5 Active Steps) ---")

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ] if torch.cuda.is_available() else [torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=1, warmup=2, active=5, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler("./log/profiler"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:

        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            prof.step()  # Step signal to profiler scheduler
            if i >= 10:  # Exit early once profiler trace is captured
                break

    print("Profiler trace saved to `./log/profiler`.")
    print("View with: tensorboard --logdir=./log/profiler")


# ======================
# ENTRY POINT
# ======================
if __name__ == "__main__":
    if USE_TORCH_PROFILER:
        run_torch_profiler()
    else:
        run_benchmark()