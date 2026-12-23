# One thin layer per model on a shared runtime, so four versions do not mean four
# dependency installs.
ARG BASE
FROM ${BASE}
ARG MODEL
COPY --chown=appuser ${MODEL}/ /models/
ENV MODEL_VERSION=${MODEL}
