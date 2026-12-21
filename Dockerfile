FROM python:3.15-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
    && apt-get clean && useradd --create-home --uid 10001 ecg
WORKDIR /opt/ecg/dashboard
COPY dashboard/requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check
COPY Group01_ECG_IEEE/ /opt/ecg/Group01_ECG_IEEE/
COPY dashboard/ ./
RUN chown -R ecg:ecg /opt/ecg/dashboard/runs
USER ecg
RUN python check_dashboard.py
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=4).close()"]
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--server.fileWatcherType=none"]
