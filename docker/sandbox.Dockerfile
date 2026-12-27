FROM python:3.12-slim
RUN pip install --no-cache-dir pandas==2.3.3 numpy scikit-learn xgboost
USER 1000
