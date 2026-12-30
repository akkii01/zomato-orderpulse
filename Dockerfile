FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY orderpulse ./orderpulse
COPY data/policies ./data/policies
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "orderpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]