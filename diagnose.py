import json, sys
import pandas as pd

a = json.load(open(sys.argv[1], encoding="utf-8"))
t = pd.DataFrame(a["trajectory"])
print("duration:", a["song"]["duration"], " steps:", len(t))
print(t[["arousal", "valence", "intensity", "confidence"]].describe().round(3))
print("\nlabel counts:\n", t["emotion"].value_counts())
print("\nconfidence levels:\n", t["confidence_level"].value_counts())
print("\nmean emotion distribution:")
for k, v in sorted(a["emotion_distribution"].items(), key=lambda kv: -kv[1]):
    print(f"  {k:12s} {v:.3f}")
print("\ntransitions:", len(a["transitions"]), " moments:", len(a["moments"]))
print("tempo:", a["global_features"]["rhythm"]["tempo_bpm"],
      " key:", a["global_features"]["harmonic"]["key_estimate"])