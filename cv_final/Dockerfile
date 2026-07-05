# Dockerfile for building the CV image.


# The base image, an example deep learning VM.
# For a full list, see https://us-docker.pkg.dev/deeplearning-platform-release/gcr.io/
# For info, see https://cloud.google.com/deep-learning-vm/docs/images#supported-frameworks
FROM nvcr.io/nvidia/pytorch:25.11-py3

# Configures settings for the image.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
ENV YOLO_OFFLINE=1
ENV ULTRALYTICS_OFFLINE=1
WORKDIR /workspace

# OpenCV (pulled in by ultralytics/sahi) needs libGL + glib at runtime. The NGC
# PyTorch base does NOT ship these, so `import cv2` fails with
# "libGL.so.1: cannot open shared object file" — crashing both the TRT export
# and cv_server. Install the minimal system libs cv2 dlopen()s.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Installs your dependencies.
RUN pip install -U pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copies your source files.
COPY src .
# Pre-create models directory (weights are COPY-ed in separately at build time)
RUN mkdir -p models
RUN chmod +x startup.sh

# Starts your model server.
# startup.sh builds TensorRT .engine files on the deployment GPU (~5-15 min
# cold start; engines are NOT portable across GPU architectures), then
# launches uvicorn. Set SKIP_TRT_EXPORT=1 to skip and use .pt fallback (slower).
CMD ["./startup.sh"]
