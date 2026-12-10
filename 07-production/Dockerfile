# The Nimbus support API as a container image. Build from the REPO ROOT (docker-compose.yml does this).
FROM python:3.14-slim

# uv, copied from its official image (faster and more reproducible than pip)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PYTHONPATH=/srv
WORKDIR /srv

# 1) Dependencies first: this layer is cached until requirements.txt changes, so code edits rebuild in
#    seconds. Only the API's OWN dependencies (requirements.txt, pinned), not the whole course's: our
#    first version installed everything from pyproject.toml and the image was 5.1 GB.
COPY 07-production/requirements.txt ./requirements.txt
RUN uv pip install --system --no-cache -r requirements.txt

# 2) Then the code and data the service needs (and nothing else: see /.dockerignore).
#    course_utils is importable through PYTHONPATH=/srv; no need to install the course as a package.
COPY course_utils ./course_utils
COPY 02-rag/data/nimbus ./02-rag/data/nimbus
COPY 07-production/app ./07-production/app

# 3) Download the embedding + reranking models at BUILD time, so containers start fast and work offline
RUN python -c "from course_utils.rag import HybridRetriever, chunk_documents, load_documents; \
HybridRetriever(chunk_documents(load_documents('02-rag/data/nimbus'))).search('warm up', k=1)"

# 4) Don't run as root
RUN useradd --create-home app && chown -R app /srv
USER app
WORKDIR /srv/07-production
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
