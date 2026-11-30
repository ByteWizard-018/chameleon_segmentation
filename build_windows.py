import h5py
import numpy as np

WINDOW_SIZE = 10000
NUM_AES_WINDOWS = 200
NUM_NOISE_WINDOWS = 200

print("Loading dataset...")

f = h5py.File(
    "/home/bytewizard-018/chameleon_segmentation/data/BASE/chameleon_base_chunk_1.h5",
    "r"
)

trace0 = f["data"]["traces"]["trace_0"]
pp0 = f["metadata"]["pinpoints"]["pinpoints_0"]

X = []
y = []

print("Building AES windows...")

# AES windows
for i in range(NUM_AES_WINDOWS):

    start, end = pp0[i]

    aes_length = end - start

    if aes_length < WINDOW_SIZE:
        continue

    sample_start = start

    window = trace0[sample_start:sample_start + WINDOW_SIZE]

    X.append(window)
    y.append(1)

print("Building noise windows...")

# Noise windows between AES regions
count = 0

for i in range(len(pp0) - 1):

    current_end = pp0[i][1]
    next_start = pp0[i + 1][0]

    gap = next_start - current_end

    if gap > WINDOW_SIZE:

        noise_start = current_end

        window = trace0[noise_start:noise_start + WINDOW_SIZE]

        X.append(window)
        y.append(0)

        count += 1

    if count >= NUM_NOISE_WINDOWS:
        break

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

np.save("X.npy", X)
np.save("y.npy", y)

print("Saved X.npy and y.npy")