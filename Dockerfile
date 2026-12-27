FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.txt

COPY main.py search_agent.py parse_agent.py archive_agent.py ./

RUN addgroup --system app && \
    adduser --system --ingroup app app && \
    mkdir -p pdfs outputs && \
    chown -R app:app /app

USER app

ENTRYPOINT ["python", "main.py"]
