FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY judge_sim ./judge_sim
# Mount or bake the built index at /app/artifacts (see README "Build the index")
ENV JUDGESIM_INDEX_DIR=/app/artifacts/index JUDGESIM_PREDICTOR_PATH=/app/artifacts/outcome_model.joblib
EXPOSE 8000
CMD ["python", "-m", "judge_sim", "serve", "--port", "8000"]
