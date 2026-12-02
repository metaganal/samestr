FROM condaforge/miniforge3:24.7.1-0

LABEL maintainer="daniel.podlesny@gmail.com,cschu1981@gmail.com"
LABEL version="1.2025.111"
LABEL description="SameStr Docker Image"

ARG DEBIAN_FRONTEND=noninteractive

# procps provides `ps`, which Nextflow uses to collect task metrics
RUN apt update && \
  apt upgrade -y && \
  apt install -y --no-install-recommends procps && \
  apt clean && rm -rf /var/lib/apt/lists/*

ADD LICENSE MANIFEST.in README.md environment.yml pyproject.toml requirements.txt setup.py /opt/software/samestr/
ADD samestr /opt/software/samestr/samestr/

RUN cd /opt/software/samestr && \
  conda install -y --override-channels -c conda-forge -c bioconda python=3.9 && \
  conda env update -n base --file environment.yml && \
  pip install .
