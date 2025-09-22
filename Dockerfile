# FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime

FROM nvcr.io/nvidia/pytorch:23.12-py3
RUN apt update && \
    apt -y install git libsndfile1-dev ffmpeg

COPY requirements.txt .
RUN python3 -m pip install -r requirements.txt

# Setup working directory
ARG WORKSPACE=/workspace
RUN mkdir -p /${WORKSPACE}
WORKDIR ${WORKSPACE}
COPY . ${WORKSPACE}/