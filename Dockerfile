# Reproducible inference environment (brief §5.4, ADR-009).
#
#   docker build -t robust-har .
#   docker run --rm -v /path/to/data:/data:ro -v "$PWD/out":/out robust-har
#
# results.txt and time.txt are written to /out (the container's working directory).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
# LightGBM (R7 model member, ADR-020) loads the system OpenMP runtime libgomp.so.1, absent from
# the slim image. scikit-learn's wheel ships a libgomp; expose that one instead of apt-get, so the
# build needs no Debian mirror and the process loads a single OpenMP runtime.
RUN ln -s "$(python -c "import glob, os, sklearn; \
print(glob.glob(os.path.join(os.path.dirname(sklearn.__file__), os.pardir, 'scikit_learn.libs', 'libgomp*'))[0])")" \
    /usr/lib/libgomp.so.1

COPY infer.py ./
COPY src ./src
COPY models/model.pkl ./models/model.pkl

# Fail the build if the model cannot be loaded (catches version drift early).
RUN python -c "import sys; sys.path.insert(0, 'src'); \
from robust_har.models.bundle import load_bundle; from pathlib import Path; \
load_bundle(Path('models/model.pkl')); print('model OK')"

RUN useradd --create-home --uid 1000 runner && mkdir /out && chown runner /out
USER runner
WORKDIR /out
ENTRYPOINT ["python", "/app/infer.py"]
CMD ["/data"]
