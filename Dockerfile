# App image (API + Streamlit UI). Also works as a Hugging Face Space (SDK: docker, port 7860).
# Spaces cannot run Docker-in-Docker, so there SANDBOX_MODE=local is used (AST check + subprocess + timeout).
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python eval/make_tasks.py && useradd -m -u 1000 user && chown -R user /app
USER user

ENV PYTHONUNBUFFERED=1 SANDBOX_MODE=auto EMBEDDINGS=auto
EXPOSE 7860 8000
CMD ["streamlit", "run", "app/ui/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
