FROM spark:4.0.5-python3
USER root
RUN python3 -m pip install --default-timeout=1000 --retries 10 --no-cache-dir \
    numpy==2.2.6 pandas==2.2.3 scikit-learn==1.7.2 matplotlib==3.10.3
USER spark
