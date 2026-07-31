import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time

# ======================
# CONFIG
# ======================
BATCH_SIZE = 64
NUM_WORKERS = 2
PIN_MEMORY = True
EPOCHS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# ======================
# DATASET
# ======================
transform = transforms.Compose([
    transforms.Resize((128, 128)),   # BIG increase in work
    transforms.RandomRotation(45),
    transforms.RandomHorizontalFlip(),
    transforms.GaussianBlur(5),
    transforms.ToTensor(),
])
train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)


train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

# ======================
# MODEL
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
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

model = SimpleCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======================
# TRAINING LOOP
# ======================
for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    
    total_data_time = 0
    total_compute_time = 0
    total_time = 0

    for i, (inputs, labels) in enumerate(train_loader):
        batch_start = time.time()

        # ======================
        # DATA → GPU
        # ======================
        data_ready = time.time()

        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        data_done = time.time()

        # ======================
        # COMPUTE
        # ======================
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        compute_done = time.time()

        # ======================
        # TIMING
        # ======================
        data_time = data_done - data_ready
        compute_time = compute_done - data_done
        batch_time = compute_done - batch_start

        total_data_time += data_time
        total_compute_time += compute_time
        total_time += batch_time

        if i % 100 == 0:
            print(f"Batch {i}: "
                  f"Data {data_time:.4f}s | "
                  f"Compute {compute_time:.4f}s | "
                  f"Total {batch_time:.4f}s")

    print(f"\nEpoch Summary:")
    print(f"Avg Data Time: {total_data_time / len(train_loader):.4f}s")
    print(f"Avg Compute Time: {total_compute_time / len(train_loader):.4f}s")
    print(f"Avg Total Time: {total_time / len(train_loader):.4f}s")