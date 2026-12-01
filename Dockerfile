# Public-demo image: the classifier decides, answers quote policy, no LLM and no API key needed.
#   docker build -t triage-stack .
#   docker run -p 8780:7860 triage-stack      then open http://127.0.0.1:8780
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user src ./src
COPY --chown=user kb ./kb
COPY --chown=user data ./data
# CPU-only torch keeps the image small; transformers is only used to embed policy paragraphs.
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -e . transformers
# Do the slow work at build time: download Banking77, train the classifier, fetch the embedding model.
RUN mkdir -p results && python -c "from triage.classifier import Classifier; from triage.dense import Embedder; Classifier.trained(); Embedder()"
EXPOSE 7860
CMD ["python", "-m", "triage.api", "--no-llm", "--retrieval", "dense", "--host", "0.0.0.0", "--port", "7860", "--rate-limit", "30"]
