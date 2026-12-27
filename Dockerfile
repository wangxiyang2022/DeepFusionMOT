# DeepFusionMOT (RA-L 2022) on the KITTI tracking training set, CPU only.
#
#   docker build -t deepfusionmot .
#   docker run --rm --init deepfusionmot
#
# The container downloads the KITTI calibration and OXTS files (8.4 MB, public
# server). To keep the outputs or to run without network, mount a folder:
#   docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD/out:/out" deepfusionmot
# (a second run finds the archives in out/kitti_zips and needs no network).
#
# The numbers of the paper and the README come from the code before April 2023:
#   docker run --rm --init deepfusionmot python run_paper_version.py
FROM python:3.8-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
 && pip install --no-cache-dir torch==1.13.1+cpu \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple

# Official TrackEval at a fixed commit, beside the modified copy of the repository
ARG TRACKEVAL=12c8791b303e0a0b50f753af204249e622d0281a
ADD https://github.com/JonathonLuiten/TrackEval/archive/${TRACKEVAL}.tar.gz /tmp/te.tar.gz
RUN mkdir -p /opt/TrackEval /out \
 && tar -xzf /tmp/te.tar.gz -C /opt/TrackEval --strip-components=1 \
 && rm /tmp/te.tar.gz && chmod 1777 /out

# The last commit before the refactoring; Windows path separators replaced
ARG OLD=d76eb1c8339523c4fd35b510bb63499fe5800873
ADD https://github.com/wangxiyang2022/DeepFusionMOT/archive/${OLD}.tar.gz /tmp/old.tar.gz
RUN mkdir -p /opt/deepfusion_old \
 && tar -xzf /tmp/old.tar.gz -C /opt/deepfusion_old --strip-components=1 \
 && rm /tmp/old.tar.gz \
 && grep -rlF '\\' --include=*.py /opt/deepfusion_old | xargs sed -i 's#\\\\#/#g'

COPY . /opt/deepfusion
RUN chmod -R a+rX /opt
RUN useradd --create-home demo
USER demo
WORKDIR /opt/deepfusion/docker
CMD ["python", "run_demo.py"]
