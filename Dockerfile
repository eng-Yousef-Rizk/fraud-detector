FROM spark:4.0.5-python3
USER root
RUN python3 -m pip install --no-cache-dir numpy==2.2.6 pandas==2.2.3
USER spark
