import h5py
import numpy as np

WINDOW_SIZE = 10000

NUM_START_WINDOWS = 150
NUM_MIDDLE_WINDOWS = 150
NUM_NOISE_WINDOWS = 150

print("Loading dataset...")

f = h5py.File(
    "/home/bytewizard-018/chameleon_segmentation/data/BASE/chameleon_base_chunk_1.h5",
    "r"
)

trace0 = f["data"]["traces"]["trace_0"]
pp0 = f["metadata"]["pinpoints"]["pinpoints_0"]

X = []
y = []

# ---------------------------------------------------
# CLASS 1 : AES START
# ---------------------------------------------------

print("Building AES START windows...")

for i in range(NUM_START_WINDOWS):

    start, end = pp0[i]

    if end - start < WINDOW_SIZE:
        continue

    window = trace0[start:start + WINDOW_SIZE]

    X.append(window)
    y.append(1)

# ---------------------------------------------------
# CLASS 2 : AES MIDDLE
# ---------------------------------------------------

print("Building AES MIDDLE windows...")

count = 0

for i in range(NUM_MIDDLE_WINDOWS):

    start, end = pp0[i]

    aes_length = end - start

    if aes_length < 2 * WINDOW_SIZE:
        continue

    middle_start = start + (aes_length // 2)

    if middle_start + WINDOW_SIZE >= end:
        continue

    window = trace0[middle_start:middle_start + WINDOW_SIZE]

    X.append(window)
    y.append(2)

    count += 1

# ---------------------------------------------------
# CLASS 0 : NOISE
# ---------------------------------------------------

print("Building NOISE windows...")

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

# Shuffle dataset
indices = np.random.permutation(len(X))

X = X[indices]
y = y[indices]

np.save("X_multi.npy", X)
np.save("y_multi.npy", y)

print("Saved X_multi.npy and y_multi.npy")