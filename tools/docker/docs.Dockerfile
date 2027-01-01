# Tools of the documentation build, for tools/docker.sh serve_docs: the system
# of the Docs workflow (.github/workflows/docs.yml) and sphinx-autobuild. The
# checkout is mounted, not copied; vegam is built and installed at run time.
FROM ubuntu:24.04

# socat: see cmd_serve_docs_inside in tools/docker.sh.
RUN apt-get update \
  && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates cmake doxygen g++ libeigen3-dev ninja-build python3-dev socat \
  && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

# The build requirements of vegam are installed too: building without isolation
# keeps their paths fixed, so that CMake only recompiles what changed.
COPY pyproject.toml docs/requirements.txt /tmp/requirements/
RUN cd /tmp/requirements \
  && python3 -c 'import tomllib; print(*tomllib.load(open("pyproject.toml", "rb"))["build-system"]["requires"], sep="\n")' > build.txt \
  && uv venv /opt/venv \
  && uv pip install --no-cache --python /opt/venv/bin/python -r build.txt -r requirements.txt sphinx-autobuild==2025.8.25 \
  && chmod -R a+rwX /opt/venv

# The container runs as the user of the host, who has no home directory here
# and installs vegam into /opt/venv (hence the chmod).
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
