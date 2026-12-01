# Lean public-demo image (fits Render's free 512 MB): TF-IDF classifier, keyword policy search, no LLM, no API key.
#   docker build -t triage-stack .
#   docker run -p 8780:10000 triage-stack      then open http://127.0.0.1:8780
# The full demo (embedding search) is in deploy/huggingface/Dockerfile.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=10000
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user src ./src
COPY --chown=user kb ./kb
COPY --chown=user data ./data
RUN pip install --user -e .
# Train the classifier at build time so the first request is fast.
RUN mkdir -p results && python -c "from triage.classifier import Classifier; Classifier.trained()"
EXPOSE 10000
CMD ["sh", "-c", "python -m triage.api --no-llm --retrieval docs --host 0.0.0.0 --port ${PORT} --rate-limit 30"]
