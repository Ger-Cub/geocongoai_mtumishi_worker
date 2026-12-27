FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Runtime QGIS uses shared libraries. Skip Boost development headers and manuals.
RUN printf '%s\n' 'path-exclude=/usr/include/boost/*' 'path-exclude=/usr/share/man/*' > /etc/dpkg/dpkg.cfg.d/01-mtumishi-runtime \
    && apt-get update && apt-get install -y --no-install-recommends python3-qgis \
    && rm -rf /var/lib/apt/lists/* /etc/dpkg/dpkg.cfg.d/01-mtumishi-runtime \
    && /usr/bin/python3 -c "from qgis.core import QgsApplication"

COPY vendor/geocongoai-0.5.1-py3-none-any.whl ./vendor/
RUN echo 'aef590bfa67fda23e3a415c6b1c5cfb69d9cc87cf373d8bbd9b3856eacb87c59  vendor/geocongoai-0.5.1-py3-none-any.whl' | sha256sum -c -
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

RUN python -c "from importlib.metadata import version; assert version('geocongoai') == '0.5.1', version('geocongoai')"
COPY worker ./worker

EXPOSE 8000

CMD ["python", "-m", "worker.main"]
