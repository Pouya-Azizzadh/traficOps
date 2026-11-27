# Create per-service databases so MLflow and Airflow get isolated DBs.
CREATE DATABASE traficops_mlflow;
CREATE DATABASE traficops_airflow;