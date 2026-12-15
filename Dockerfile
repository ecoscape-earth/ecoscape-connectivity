# Build with `make docker-cpu` or `make docker-gpu`. 
# Use TORCH build argument (--build-arg) to select PyTorch build:
#   - cpu (CPU only, small)
#   - cu132 (CUDA 13.2, for NVIDIA GPUs); see the extras in pyproject.toml. 
# Follows https://docs.astral.sh/uv/guides/integration/docker/

# The release in .python-version.
FROM python:3.14.10-slim

# The uv release that wrote uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.13.11 /uv /uvx /bin/

# The GDAL in rasterio's wheels links to the system libexpat, which the slim
# image leaves out; see https://github.com/rasterio/rasterio/discussions/3257
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Use this image's Python instead of downloading one, compile bytecode for a
# faster start, copy files out of the cache mount instead of linking them,
# and leave out the dev dependency group.
ENV UV_PYTHON_DOWNLOADS=0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

ARG TORCH=cpu

WORKDIR /app

# Dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=.python-version,target=.python-version \
    uv sync --frozen --no-install-project --extra "$TORCH"

# EcoScape
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra "$TORCH"

ENV PATH="/app/.venv/bin:$PATH"

COPY assets/habitat_CA.tif assets/terrain_CA.tif assets/permeability_CA.csv /sample/

# With no arguments, runs the sample and writes the results to /output.
# Arguments replace the whole sample run.
ENTRYPOINT ["ecoscape-connectivity"]
CMD ["--habitat", "/sample/habitat_CA.tif", \
     "--landcover", "/sample/terrain_CA.tif", \
     "--permeability", "/sample/permeability_CA.csv", \
     "--connectivity", "/output/connectivity_CA.tif", \
     "--flow", "/output/flow_CA.tif"]
