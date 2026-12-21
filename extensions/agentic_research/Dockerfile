FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY research_agent ./research_agent
RUN useradd --create-home --uid 10001 appuser
USER 10001
ENTRYPOINT ["python", "-m", "research_agent.cli"]
CMD ["Show the latest gas price and explain demand drivers"]
