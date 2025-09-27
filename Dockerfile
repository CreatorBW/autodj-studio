FROM python:3.11-slim

# System deps for librosa/moviepy/rubberband
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 rubberband-cli build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
# EITHER uncomment next line *and* include the file in repo…
# COPY streamlit.toml ./streamlit.toml
# …OR generate a default config:
RUN printf "[server]\nheadless=true\nenableXsrfProtection=true\nenableCORS=true\nmaxUploadSize=2048\n" > /app/streamlit.toml

ENV NUMBA_DISABLE_JIT=1
ENV PORT=7860
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
