"""
PyTorch port of the custom CNN defined in ../train_and_evaluate.py (read
only, never modified). Architecture, layer order, and hyperparameters are
copied exactly from that file's cell 4 (verified by reading it directly,
not from memory):

    Conv2D(32, 3, padding='same', activation='relu')
    BatchNormalization()
    Conv2D(32, 3, activation='relu')                # padding='valid' (Keras default)
    BatchNormalization()
    MaxPool2D(2)
    Dropout(0.25)
    Conv2D(64, 3, padding='same', activation='relu')
    BatchNormalization()
    Conv2D(64, 3, activation='relu')
    BatchNormalization()
    MaxPool2D(2)
    Dropout(0.25)
    Conv2D(128, 3, padding='same', activation='relu')
    BatchNormalization()
    Conv2D(128, 3, activation='relu')
    BatchNormalization()
    MaxPool2D(2)
    Dropout(0.3)
    Conv2D(256, 3, padding='same', activation='relu')
    BatchNormalization()
    MaxPool2D(2)
    Dropout(0.4)
    GlobalAveragePooling2D()
    Dense(512, activation='relu')
    BatchNormalization()
    Dropout(0.5)
    Dense(22, activation='softmax')

IMPORTANT faithfulness note: in the Keras model, each Conv2D's
activation='relu' is applied INSIDE the conv layer, before the following
BatchNormalization -- i.e. the order per block is Conv -> ReLU -> BN, NOT
the more common Conv -> BN -> ReLU. This port preserves that exact order;
getting it backwards would silently change the model's behavior while
still "looking like" a faithful port at a glance.

Two deliberate, framework-driven (not architectural) differences from the
Keras model, noted here rather than left implicit:
  1. Keras 'same' padding for a stride-1 3x3 conv is equivalent to
     PyTorch padding=1; Keras 'valid' is PyTorch padding=0. Both are used
     exactly where the Keras model uses them (see comments below).
  2. The final Dense layer outputs raw logits here, not softmax
     probabilities -- this is because PyTorch's nn.CrossEntropyLoss
     expects logits and applies log-softmax internally. This is a
     framework-convention difference, not an architecture change; call
     .softmax(dim=1) on the output if you need probabilities (train.py's
     evaluation code does this where needed).
"""
import torch
import torch.nn as nn


class LeafDiseaseCNN(nn.Module):
    def __init__(self, num_classes: int = 22):
        super().__init__()

        # --- Block 1: 32 filters ---
        self.conv1a = nn.Conv2d(3, 32, kernel_size=3, padding=1)   # 'same'
        self.bn1a = nn.BatchNorm2d(32)
        self.conv1b = nn.Conv2d(32, 32, kernel_size=3, padding=0)  # 'valid'
        self.bn1b = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout(0.25)

        # --- Block 2: 64 filters ---
        self.conv2a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(64)
        self.conv2b = nn.Conv2d(64, 64, kernel_size=3, padding=0)
        self.bn2b = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        self.drop2 = nn.Dropout(0.25)

        # --- Block 3: 128 filters ---
        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(128)
        self.conv3b = nn.Conv2d(128, 128, kernel_size=3, padding=0)
        self.bn3b = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        self.drop3 = nn.Dropout(0.3)

        # --- Block 4: 256 filters (single conv, matching the Keras model) ---
        self.conv4a = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)
        self.drop4 = nn.Dropout(0.4)

        # --- Head ---
        self.gap = nn.AdaptiveAvgPool2d(1)  # GlobalAveragePooling2D equivalent
        self.fc1 = nn.Linear(256, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.drop_fc = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)  # raw logits, see module docstring

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Block 1
        x = self.relu(self.conv1a(x))
        x = self.bn1a(x)
        x = self.relu(self.conv1b(x))
        x = self.bn1b(x)
        x = self.pool1(x)
        x = self.drop1(x)

        # Block 2
        x = self.relu(self.conv2a(x))
        x = self.bn2a(x)
        x = self.relu(self.conv2b(x))
        x = self.bn2b(x)
        x = self.pool2(x)
        x = self.drop2(x)

        # Block 3
        x = self.relu(self.conv3a(x))
        x = self.bn3a(x)
        x = self.relu(self.conv3b(x))
        x = self.bn3b(x)
        x = self.pool3(x)
        x = self.drop3(x)

        # Block 4
        x = self.relu(self.conv4a(x))
        x = self.bn4a(x)
        x = self.pool4(x)
        x = self.drop4(x)

        # Head
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.bn_fc1(x)
        x = self.drop_fc(x)
        x = self.fc2(x)
        return x


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_params_including_bn_buffers(model: nn.Module) -> int:
    """
    Keras's model.count_params() sums ALL weights (trainable + non-trainable),
    which for BatchNormalization includes moving_mean/moving_variance.
    PyTorch's idiomatic sum(p.numel() for p in model.parameters()) excludes
    BatchNorm's running_mean/running_var since those are buffers, not
    nn.Parameters (they're EMA-updated, not backprop-updated). Both models
    have identical architecture and identical NUMBER of stored values --
    this function counts the PyTorch side the same way Keras counts, for a
    true apples-to-apples comparison instead of a misleading raw mismatch.
    """
    param_count = sum(p.numel() for p in model.parameters())
    buffer_count = sum(b.numel() for name, b in model.named_buffers()
                        if "running_mean" in name or "running_var" in name)
    return param_count + buffer_count


if __name__ == "__main__":
    # Smoke test only -- no data, no training, no GPU required.
    m = LeafDiseaseCNN(num_classes=22)
    total = count_params(m)
    total_keras_equiv = count_params_including_bn_buffers(m)
    print(f"Trainable parameters (PyTorch .parameters() convention): {total:,}")
    print(f"Keras-equivalent count (+ BatchNorm running_mean/running_var buffers): {total_keras_equiv:,}")
    print(f"Matches Keras checkpoint (729,910), apples-to-apples: {total_keras_equiv == 729910}")
    print(f"(Raw PyTorch .parameters() count intentionally differs from 729,910 by "
          f"{729910 - total:,} -- exactly 2x the total BatchNorm channel count across "
          f"all 9 BN layers, i.e. the running_mean+running_var buffers Keras counts "
          f"and PyTorch's .parameters() doesn't. Architecturally identical.)")

    dummy = torch.randn(2, 3, 128, 128)
    out = m(dummy)
    print(f"Forward pass output shape: {tuple(out.shape)} (expected: (2, 22))")

    # Per-block param breakdown, for a side-by-side check against
    # reviewer_analysis/architecture/03_param_breakdown.md's Keras numbers.
    def block_params(*modules):
        return sum(count_params(mod) for mod in modules)

    b1 = block_params(m.conv1a, m.bn1a, m.conv1b, m.bn1b)
    b2 = block_params(m.conv2a, m.bn2a, m.conv2b, m.bn2b)
    b3 = block_params(m.conv3a, m.bn3a, m.conv3b, m.bn3b)
    b4 = block_params(m.conv4a, m.bn4a)
    head = block_params(m.fc1, m.bn_fc1)
    out_layer = block_params(m.fc2)
    print()
    print(f"Block 1: {b1:,} (Keras: 10,400)")
    print(f"Block 2: {b2:,} (Keras: 55,936)")
    print(f"Block 3: {b3:,} (Keras: 222,464)")
    print(f"Block 4: {b4:,} (Keras: 296,192)")
    print(f"Dense head (fc1+bn): {head:,} (Keras: 133,632)")
    print(f"Output layer: {out_layer:,} (Keras: 11,286)")
    print(f"Sum: {b1+b2+b3+b4+head+out_layer:,}")
