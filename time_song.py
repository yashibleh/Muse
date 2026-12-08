import glob, time
import numpy as np
from app.config import settings
from app.datasets.preprocessing import song_windows

files = sorted(glob.glob("datasets/raw/DEAM/**/*.mp3", recursive=True))[:3]
for f in files:
    t = time.time()
    song_windows(f, np.arange(15, 45, 0.5), settings)
    print(f"{time.time() - t:.1f} s  {f}")