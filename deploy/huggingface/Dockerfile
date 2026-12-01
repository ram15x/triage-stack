# Hugging Face Space: builds the demo straight from the public GitHub repo, so this folder holds only two files.
# To publish a newer version, push to GitHub, then Settings > "Factory rebuild" on the Space.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user
ARG REF=main
RUN git clone --depth 1 --branch ${REF} https://github.com/ram15x/triage-stack.git app
WORKDIR /home/user/app
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -e . transformers
RUN mkdir -p results && python -c "from triage.classifier import Classifier; from triage.dense import Embedder; Classifier.trained(); Embedder()"
EXPOSE 7860
CMD ["python", "-m", "triage.api", "--no-llm", "--retrieval", "dense", "--host", "0.0.0.0", "--port", "7860", "--rate-limit", "30"]
