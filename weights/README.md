# FLAVR checkpoints

Run `python scripts/download_weights.py 2 4 8` or supply existing
`FLAVR_{2,4,8}x.pth` paths directly. The downloader checks the files against
SHA-256 hashes of the recovered checkpoints before installing them. Checkpoint
files are intentionally ignored by Git.
