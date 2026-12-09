# Data

This repo ships **no video**.

Measurements were run on two separate tracks:

- **public** — open video-QA datasets. Reproducible: the loader and the dataset
  identifiers are here, the frames are not redistributed.
- **internal** — industrial camera footage under commercial agreement. Workers
  are identifiable individuals, so the footage is not redistributable at any
  resolution. Results from this track are reported as aggregate numbers only:
  no frames, no site names, no timestamps.

Research benchmarks belong to the public track. They are downloaded and
converted by a script (`scripts/fetch_tempcompass.py`) into a folder
outside this repo; neither the videos nor the converted manifest are
committed. Anyone can regenerate them with the same command.

Both tracks emit the same `Sample` shape, so one harness runs both.
