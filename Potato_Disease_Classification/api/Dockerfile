FROM python:3.12-slim-trixie

WORKDIR /usr/src/app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . ./api

CMD ["uvicorn", "api.main_Routers:app", "--host", "0.0.0.0", "--port", "8000"]
