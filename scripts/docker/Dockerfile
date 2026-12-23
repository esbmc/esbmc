# ESBMC from the official release binaries, on x86-64 and ARM64 hosts:
#   docker build -t esbmc scripts/docker
#   docker run --rm --user "$(id -u):$(id -g)" -v "${PWD}:/work" esbmc file.c
# For another release, pass ESBMC_VERSION and both SHA-256 digests from its
# release page as --build-arg.
FROM ubuntu:24.04

# libc6-dev provides the C headers that ESBMC parses.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libc6-dev \
    && rm -rf /var/lib/apt/lists/*

ARG ESBMC_VERSION=v8.9
ARG ESBMC_SHA256_AMD64=883c96da91183c53225a1b8d063e9351f8e7049c6add30d2eb6dbfe13add90c3
ARG ESBMC_SHA256_ARM64=283c1b18052b7771de9361d01cc3855e46a4797681cf1e3e830e85dd6ae20c9f

# Select by the image's own architecture: a cached base image of the other
# architecture would otherwise pair the binary with the wrong headers.
RUN set -eu; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) asset=esbmc-linux.zip; sum="$ESBMC_SHA256_AMD64" ;; \
      arm64) asset=esbmc-linux-armv8.zip; sum="$ESBMC_SHA256_ARM64" ;; \
      *) echo "no ESBMC release for $arch" >&2; exit 1 ;; \
    esac; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl unzip; \
    curl -fsSL -o /tmp/esbmc.zip \
      "https://github.com/esbmc/esbmc/releases/download/${ESBMC_VERSION}/${asset}"; \
    echo "${sum}  /tmp/esbmc.zip" | sha256sum -c -; \
    unzip -q /tmp/esbmc.zip -d /opt; \
    rm /tmp/esbmc.zip; \
    apt-get purge -y --auto-remove curl unzip; \
    rm -rf /var/lib/apt/lists/*; \
    ln -s /opt/release/bin/esbmc /usr/local/bin/esbmc; \
    esbmc --version

# Under --user there is no home directory; keep tool state out of /work.
ENV HOME=/tmp
WORKDIR /work
ENTRYPOINT ["esbmc"]
