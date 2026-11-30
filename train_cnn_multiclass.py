import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

print("Loading dataset...")

X = np.load("X_multi.npy")
y = np.load("y_multi.npy")

# Normalize
X = (X - X.mean()) / X.std()

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train).unsqueeze(1)
X_test = torch.tensor(X_test).unsqueeze(1)

y_train = torch.tensor(y_train).long()
y_test = torch.tensor(y_test).long()

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

print("Building CNN...")

class SimpleCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv1d(1, 8, kernel_size=11)
        self.pool = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(8, 16, kernel_size=11)

        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(39872, 64)

        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):

        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = self.relu(self.fc1(x))

        x = self.fc2(x)

        return x

model = SimpleCNN()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

train_losses = []

print("Training...")

for epoch in range(10):

    model.train()

    running_loss = 0

    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(f"Epoch {epoch+1}: Loss = {epoch_loss:.4f}")

print("Evaluating...")

model.eval()

correct = 0
total = 0

all_preds = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        outputs = model(inputs)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")

# ----------------------------------------------------
# LOSS CURVE
# ----------------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(train_losses)

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.savefig("training_loss_multiclass.png")

print("Saved training_loss_multiclass.png")

# ----------------------------------------------------
# CONFUSION MATRIX
# ----------------------------------------------------

cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Noise", "AES Start", "AES Middle"]
)

disp.plot()

plt.savefig("confusion_matrix.png")

print("Saved confusion_matrix.png")