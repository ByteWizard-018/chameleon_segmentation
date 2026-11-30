import h5py
import numpy as np
import matplotlib.pyplot as plt

print("Loading dataset...")

f = h5py.File(
    "/home/bytewizard-018/chameleon_segmentation/data/BASE/chameleon_base_chunk_1.h5",
    "r"
)

trace0 = f["data"]["traces"]["trace_0"]
pp0 = f["metadata"]["pinpoints"]["pinpoints_0"]

print("Trace shape:", trace0.shape)
print("Pinpoints shape:", pp0.shape)

print("First AES regions:")
print(pp0[:10])

# Load only small region
start = 0
end = 500000

segment = trace0[start:end]

plt.figure(figsize=(15,4))
plt.plot(segment, linewidth=0.5)

# Draw AES boundaries
for s, e in pp0[:5]:
    if s < end:
        plt.axvline(s, color='red', alpha=0.6)
        plt.axvline(e, color='green', alpha=0.6)

plt.title("AES Regions in Chameleon BASE Trace")
plt.xlabel("Sample")
plt.ylabel("Power")

plt.savefig("aes_segmentation.png")

print("Saved plot as aes_segmentation.png")