# Image for isolated execution (harness/container.py). CPU-only.
#   docker build -t replicator-sandbox sandbox_image
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy scipy
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN mkdir -m 1777 /work
USER nobody
