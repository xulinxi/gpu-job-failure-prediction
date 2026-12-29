# ComputeGuard Predict: image of the prediction web service.
#
# The same image runs with plain Docker (docker run -p 9696:9696 ...) and on AWS Lambda.
# Build:  docker build -t computeguard-predict .
# Run:    docker run --rm -p 9696:9696 computeguard-predict

FROM python:3.12-slim-bookworm

# uv installs exactly the package versions pinned in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.7.19 /uv /usr/local/bin/uv

# AWS Lambda Web Adapter: on Lambda it turns invocation events into ordinary HTTP requests to
# the app below. It is a Lambda extension, so outside Lambda it is never started.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.0.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    AWS_LWA_PORT=9696 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    AWS_LWA_ASYNC_INIT=true

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
# --no-dev leaves out the notebook and test tools; bytecode is compiled now because the
# file system is read-only on Lambda.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Application code, the page for people (web/index.html) and the trained model (written by
# train.py). The chmod makes them readable for the non-root user below, whatever their
# permissions are on the build machine.
COPY features.py explain.py request_log.py predict.py ./
COPY web/index.html ./web/index.html
COPY model/model.bin ./model/model.bin
RUN chmod 644 features.py explain.py request_log.py predict.py model/model.bin web/index.html \
    && chmod 755 model web \
    && python -m compileall -q features.py explain.py request_log.py predict.py

# Do not run as root.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

EXPOSE 9696
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9696/health', timeout=2)"]

# Absolute path: the command must not depend on how the platform sets PATH.
CMD ["/app/.venv/bin/uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
