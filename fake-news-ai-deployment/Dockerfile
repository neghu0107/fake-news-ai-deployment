FROM python:3.11

WORKDIR /app

COPY . .

RUN pip install --default-timeout=200 --no-cache-dir -r requirements.txt

# 🔥 Train inside Docker (fixes all numpy issues)
WORKDIR /app/model_training
RUN python train_model.py

WORKDIR /app/app

CMD ["python", "app.py"]