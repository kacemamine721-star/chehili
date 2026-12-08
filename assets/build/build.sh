#!/bin/sh
# Rebuild the brand assets in a container (from the repository root): sh assets/build/build.sh
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W 2>/dev/null || pwd)/assets:/a" -v chehili-uv-cache:/root/.cache/uv \
  ghcr.io/astral-sh/uv:0.13.9-python3.11-trixie-slim \
  uv run -q --no-project --with fonttools==4.61.0,brotli==1.2.0,uharfbuzz,resvg-py,pillow==12.0.0 \
  python -I /a/build/build_brand.py /a
