# Frozen checkpoints

The 38 original PID checkpoints are retained without retraining. The source manifest `SHA256_MANIFEST.json` uses archive-root relative paths: checkpoint entries are under `checkpoints/`, and the two data entries refer to the original files now restored under `data/`. Use only trusted checkpoints from this repository. The original files and their SHA-256 values matched during local validation.

New training via the live notebook engine writes to `runs/`, never here.
