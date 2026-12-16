FROM python:3.11.12-slim-bookworm
WORKDIR study
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -B -m cotam.study --help
ENTRYPOINT ["python", "-m", "cotam.study"]
