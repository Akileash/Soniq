FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml ./
RUN pip install --no-cache-dir numpy scipy ai-edge-litert pillow cryptography segno "cyberwave>=0.7.8" pytest

# YAMNet (Google, Apache-2.0): 521 everyday sound classes, runs on CPU
ADD https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/audio_classification/android/lite-model_yamnet_classification_tflite_1.tflite models/yamnet.tflite

# Gives the phone app an https address when you ask for lock screen alerts (SONIQ_PHONE_ALERTS=cloudflare). Not used otherwise
COPY --from=cloudflare/cloudflared:2026.12.2 /usr/local/bin/cloudflared /usr/local/bin/cloudflared

COPY soniq ./soniq
COPY scenes ./scenes
COPY sounds ./sounds
COPY tests ./tests
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e .

VOLUME ["/app/runs"]
EXPOSE 8080
ENTRYPOINT ["soniq"]
CMD ["serve"]
