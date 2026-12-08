# Dataset documentation (provenance)

Nothing in this repository is a dataset. No audio, annotations, predictions or metrics are shipped.
Fields marked **UNRESOLVED** could not be verified from inside the development environment (no network);
verify them on the official page before use and record the answer here.

## DEAM — used by Muse

| Field | Value |
|---|---|
| Name | DEAM (MediaEval Database for Emotional Analysis of Music) |
| Publication | Aljanaki, Yang, Soleymani (2017), "Developing a benchmark for emotional analysis of music", PLOS ONE |
| URL | **UNRESOLVED** (believed: https://cvml.unige.ch/databases/DEAM/ — confirm) |
| Version / release | **UNRESOLVED** — record the release you download |
| License | **UNRESOLVED** — read the license on the download page; do not redistribute audio unless permitted |
| Number of songs | **UNRESOLVED** — `deam_features.meta.json` records the number actually processed |
| Annotation type | Time-varying (dynamic) arousal and valence; song-level annotations also exist |
| Used by Muse | Audio + dynamic arousal/valence only. DEAM's precomputed features are NOT used. |
| NOT contained | Labels for nostalgia, longing, tension, awe, catharsis, reflection, serenity, loneliness, triumph, melancholy |

Annotation scale is detected at load time ([-1, 1] kept; a 1–9 scale mapped by (x−5)/4) and logged in
`datasets/processed/deam_features.meta.json`.

## Candidate datasets for higher-order emotions — NOT yet investigated or integrated

Discovery (audio present? emotion labels? time-varying? size? license? fit with Muse's scheme?) has not been
done; no candidate below has been verified. Do not integrate any without answering all nine discovery questions.

| Candidate | Why it may matter | Status |
|---|---|---|
| Emotify (GEMS-9 induced-emotion tags) | Categorical, includes categories closer to higher-order emotions | UNVERIFIED |
| MTG-Jamendo (mood/theme tags) | Large, song-level mood tags | UNVERIFIED; song-level only, not time-varying |
| MagnaTagATune | Song/clip tags, some mood-related | UNVERIFIED |

## Custom annotation dataset

None exists. `app/datasets/annotations.py` + table `human_annotations` define the schema (song_id, timestamp,
emotion, intensity, annotator_id, confidence, explanation; multi-label = several rows). Cohen's kappa, nominal
Krippendorff's alpha and label distributions are implemented for later use. Until real annotations exist,
the higher-order layer is reported as `prototype_interpretation` / "Not trained yet".
