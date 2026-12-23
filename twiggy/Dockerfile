FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV TWIGGY_HOST=0.0.0.0
ENV TWIGGY_PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "python -c 'from backend import services; services.bootstrap()' && python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000"]
