from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import sobel

sample_dir = Path("data/samples/optical_sar")
sample_dir.mkdir(parents=True, exist_ok=True)

# 1. Optical image: load real Sentinel-2 River scene from EuroSAT
opt_source = Path("data/raw/eurosat/eurosat/2750/River/River_1.jpg")
if not opt_source.exists():
    opt_source = Path("data/raw/eurosat/eurosat/2750/Forest/Forest_1.jpg")
opt_img = Image.open(opt_source).convert("RGB")
opt_path = sample_dir / "sentinel2_optical_river.png"
opt_img.save(opt_path, format="PNG")

# 2. Co-registered representative SAR backscatter representation matching this optical geometry:
opt_arr = np.array(opt_img)
gray = np.dot(opt_arr[..., :3], [0.2989, 0.5870, 0.1140])

# Water detection from optical to model specular radar reflectance:
is_water = (opt_arr[:, :, 2] > opt_arr[:, :, 0]) & (gray < 90)

# Simulate SAR radar backscatter intensity with realistic Rayleigh speckle
np.random.seed(42)
speckle = np.random.gamma(shape=2.0, scale=0.5, size=gray.shape)

sar_intensity = np.where(
    is_water,
    25.0 * speckle,  # low backscatter for specular water
    gray * 1.1 * speckle  # volume / surface backscatter
)

# Add double-bounce bright returns on high-contrast edges
edges = np.hypot(sobel(gray, 0), sobel(gray, 1))
sar_intensity = np.where(edges > 150, np.clip(sar_intensity + 120.0, 0, 255), sar_intensity)
sar_arr = np.clip(sar_intensity, 0, 255).astype(np.uint8)

sar_img = Image.fromarray(sar_arr, mode="L")
sar_path = sample_dir / "sentinel1_sar_river.png"
sar_img.save(sar_path, format="PNG")

print(f"Prepared demonstration pair in {sample_dir}:")
print(f"  Optical: {opt_path} ({opt_path.stat().st_size} bytes)")
print(f"  SAR:     {sar_path} ({sar_path.stat().st_size} bytes)")
