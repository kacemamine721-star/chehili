# Test of complex models only (D-111): the chehili image plus PyTorch (CPU) and TabICLv2. Never used by the pipeline.
FROM chehili:dev
USER root
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip freeze --python /opt/venv/bin/python --exclude-editable > /tmp/keep.txt \
 && uv pip install --python /opt/venv/bin/python --constraint /tmp/keep.txt \
      --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match "torch==2.9.1+cpu" "tabicl==2.2.1" \
 && rm /tmp/keep.txt
ENV HF_HUB_DISABLE_TELEMETRY=1
USER app
