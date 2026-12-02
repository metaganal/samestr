# SameStr image: the pixi `default` environment (pyproject.toml, pixi.lock) at
# /opt/samestr, with no conda in the image.
#
#   docker build -t samestr .
#   docker run --rm samestr samestr --help
#
# Two stages: pixi installs exactly what pixi.lock says in the first; the
# second is a plain Ubuntu with only /opt/samestr copied in, so pixi and its
# caches are not in the image. Both are Ubuntu 24.04, so the environment sees
# the glibc it was installed against.

FROM ghcr.io/prefix-dev/pixi:0.53.0-noble AS build

WORKDIR /opt/samestr
COPY pyproject.toml pixi.lock setup.py MANIFEST.in README.md LICENSE requirements.txt ./
COPY samestr ./samestr

# --locked: fails instead of re-solving when pixi.lock is out of date
RUN pixi install --locked -e default && \
    rm -rf /root/.cache .pixi/envs/default/pkgs && \
    find /opt/samestr -name __pycache__ -prune -exec rm -rf {} +


FROM public.ecr.aws/docker/library/ubuntu:24.04

LABEL org.opencontainers.image.title="samestr" \
      org.opencontainers.image.description="SameStr: shared strains in metagenomes (metaganal fork)" \
      org.opencontainers.image.licenses="AGPL-3.0" \
      org.opencontainers.image.source="https://github.com/metaganal/samestr"

# procps provides `ps`, which Nextflow uses to collect task metrics
RUN apt-get update && \
    apt-get install -y --no-install-recommends procps && \
    rm -rf /var/lib/apt/lists/*

# the environment and the (editable) source it points to, at the same path
COPY --from=build /opt/samestr /opt/samestr

ENV PATH=/opt/samestr/.pixi/envs/default/bin:$PATH \
    CONDA_PREFIX=/opt/samestr/.pixi/envs/default \
    PYTHONDONTWRITEBYTECODE=1 \
    LC_ALL=C.UTF-8

CMD ["samestr", "--help"]
