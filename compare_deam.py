import pandas as pd
d = pd.read_csv("datasets/processed/deam_features.csv", usecols=["song_id", "arousal", "valence"])
s = d.groupby("song_id").mean()
print("DEAM per-song mean annotations (percentiles):")
print(s.describe(percentiles=[.05, .25, .5, .75, .95]).round(3))
for name, v in (("arousal", 0.155), ("valence", 0.101)):
    print(f"{name}: this song's predicted mean {v} sits at "
          f"{(s[name] < v).mean():.0%} of DEAM songs' mean annotation")