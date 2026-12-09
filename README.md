# Predictive Maintenance System | Machine Learning & Real-Time Monitoring

A machine learning-based predictive maintenance prototype designed to monitor industrial machine conditions, analyze sensor measurements, estimate failure risk, and generate automated alerts for high-risk predictions.

The solution combines a Random Forest model with simulated sensor data, data validation, Power BI reporting, webhook notifications, and Docker-based deployment.

## 1. Project Introduction

Unexpected machine failures can interrupt industrial operations and increase maintenance costs. This project explores how machine learning can support machine health monitoring by identifying potentially risky operating conditions from sensor measurements.

The application follows an end-to-end workflow in which simulated sensor readings are processed, checked for data quality, passed through a trained classification model, and evaluated against a predefined failure-risk threshold.

The main objective is to demonstrate how different components of a predictive maintenance pipeline can work together in a practical prototype.

## 2. Core Capabilities

- **Machine Failure Prediction:** Uses a trained Random Forest classifier to estimate failure probability from machine sensor measurements.
- **Sensor Data Simulation:** Produces new machine readings at regular two-second intervals.
- **Data Quality Checks:** Detects missing values, invalid inputs, and readings outside configured limits.
- **Risk-Based Monitoring:** Assigns machine status according to the predicted failure probability.
- **Automated Notifications:** Sends webhook requests whenever the prediction reaches the configured 70% threshold.
- **Data Logging:** Stores sensor readings, predictions, and rejected records in CSV files.
- **Power BI Reporting:** Presents monitoring statistics and machine condition analysis through an interactive dashboard.
- **Docker Support:** Packages the monitoring application into a container for deployment.

## 3. Technology Stack

| Component | Tools / Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Dashboard Development | Power BI |
| Container Platform | Docker |
| Data Source | AI4I 2020 Dataset |
| Sensor Simulation | Python |
| Notifications | Webhook |
| Version Control | Git & GitHub |

## 4. System Workflow

```text
Simulated Industrial Sensors
            |
            v
     Incoming Readings
            |
            v
   Data Quality Validation
            |
            v
    Random Forest Model
            |
            v
   Failure Probability Score
            |
            v
     Risk Threshold Check
            |
       +----+----+
       |         |
       v         v
     NORMAL   HIGH RISK
       |         |
       v         v
   CSV Logging  Webhook Alert
       |
       v
   Power BI Dashboard
```

## 5. Repository Structure

```text
Predictive-Maintenance/
│
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── DEPLOYMENT.md
├── Predictive Performance.pbix
│
├── models/
│   └── random_forest.pkl
│
├── notebooks/
│   └── predictive_performance.ipynb
│
├── src/
│   ├── data_quality.py
│   ├── data_simulator.py
│   ├── drift_detection.py
│   ├── real_time_monitor.py
│   ├── test_alert.py
│   └── webhook_alert.py
│
└── logs/
    ├── sensor_logs.csv
    └── data_quality_errors.csv
```

## 6. Dataset and Machine Learning

The model is developed using the **AI4I 2020 Predictive Maintenance Dataset**, which contains industrial machine operating measurements and failure labels.

### Dataset Summary

| Dataset Information | Value |
|---|---:|
| Total Observations | 10,000 |
| Normal Observations | 9,661 |
| Failure Observations | 339 |
| Input Features | 6 |
| Sensor Measurements | 5 |
| Categorical Inputs | 1 |

### Input Features

The classifier uses the following inputs:

1. Machine Type
2. Air Temperature (K)
3. Process Temperature (K)
4. Rotational Speed (rpm)
5. Torque (Nm)
6. Tool Wear (min)

### Model Configuration

- Classification algorithm: Random Forest
- Number of estimators: 200
- Maximum tree depth: 12
- Minimum samples split: 5
- Class balancing: Enabled
- Random state: 42

The model was trained using a training and testing split, with preprocessing incorporated into the machine learning pipeline.

### Model Evaluation

The following results were obtained on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 97.9% |
| Precision | 73.2% |
| Recall | 60.3% |
| F1 Score | 66.1% |
| ROC-AUC | 97.05% |

These metrics describe classification performance on the available test dataset. Accuracy alone should not be used to assess failure detection because the dataset contains significantly more normal observations than failure observations.

## 7. Sensor Data Processing and Validation

A Python-based generator acts as the simulated source of industrial sensor measurements.

New readings are produced every two seconds, providing approximately 0.5 readings per second.

### Parameters Under Observation

| Parameter | Unit |
|---|---|
| Air Temperature | Kelvin |
| Process Temperature | Kelvin |
| Rotational Speed | RPM |
| Torque | Nm |
| Tool Wear | Minutes |

### Validation Mechanism

Before a reading is sent to the prediction model, the validation module checks whether the input is suitable for processing.

The checks include:

- Verification of required sensor fields.
- Detection of missing or non-numeric values.
- Identification of invalid machine categories.
- Detection of non-finite measurements.
- Range validation for sensor parameters.

Records that fail validation are excluded from prediction and saved in the data quality error log.

## 8. Machine Failure Risk and Notifications

The monitoring application converts model output into a machine status using a 0.70 probability threshold.

| Predicted Probability | Classification |
|---|---|
| Less than 70% | NORMAL |
| 70% or higher | HIGH RISK |

When the probability reaches or exceeds the threshold, the application initiates a webhook request.

The notification payload contains the alert category, predicted probability, threshold information, machine status, and corresponding sensor measurements.

The webhook endpoint is loaded through the `WEBHOOK_URL` environment variable. No private webhook URL is embedded in the Python source code.

## 9. Power BI Dashboard

The monitoring data is connected to Power BI to provide a consolidated view of machine conditions and prediction activity.

### Dashboard Metrics

- Total number of sensor readings.
- Average predicted failure risk.
- Count of high-risk alerts.
- Number of normal readings.
- Failure probability trend.
- Sensor condition analysis.
- Individual monitoring records.

The dashboard uses CSV monitoring logs as its data source. Refreshing the dataset currently requires a manual refresh in Power BI.

## 10. Running the Project with Docker

Docker is used to package the monitoring application and its Python dependencies into a container.

### Prerequisites

- Windows 10/11
- Python 3.11+
- Docker Desktop
- WSL 2
- Power BI Desktop

### Step 1: Clone the Repository

```bash
git clone https://github.com/theanshpandeyy/Predictive-Maintenance.git
cd Predictive-Maintenance
```

### Step 2: Create the Docker Image

```bash
docker build -t predictive-maintenance .
```

### Step 3: Configure Webhook Notifications

Set the webhook endpoint in Windows CMD:

```cmd
set WEBHOOK_URL=YOUR_WEBHOOK_URL
```

Use your own private endpoint. Never publish its actual value in source code or repository files.

### Step 4: Start the Monitoring Container

```cmd
docker run --name predictive-monitor -e WEBHOOK_URL="%WEBHOOK_URL%" -v "%cd%\logs:/app/logs" predictive-maintenance
```

The application will start generating sensor readings, validating inputs, calculating failure probabilities, and writing monitoring records to the host logs directory.

### Step 5: Stop the Application

Use:

```text
Ctrl + C
```

### Step 6: Remove the Stopped Container

```bash
docker rm predictive-monitor
```

### Step 7: Check Available Docker Images

```bash
docker images
```

For additional setup instructions and troubleshooting, see [DEPLOYMENT.md](DEPLOYMENT.md).

## 11. Additional Monitoring and Reliability Checks

Apart from prediction and alert generation, the project includes supporting checks for monitoring reliability.

**Data Quality Monitoring**
- Invalid records are detected before model inference.
- Rejected readings are maintained separately in a CSV log.

**Drift Detection**
- Compares recent sensor measurements against historical reference statistics.
- Flags deviations exceeding the configured three-standard-deviation limit.
- Implemented as a demonstration-level statistical check.

**Alert Threshold Testing**
- Tests predictions below, at, and above the 70% threshold.
- Verifies that high-risk classifications trigger the alert mechanism.

## 12. Known Limitations

The current implementation is a working prototype and has several boundaries:

- Sensor measurements are generated through simulation rather than collected from physical equipment.
- The current ingestion rate is approximately 0.5 readings per second and has not been benchmarked for production-scale workloads.
- The AI4I 2020 dataset provides observation-level failure labels rather than validated timestamps for failures occurring within the next 24 hours.
- Consequently, the current classifier predicts the dataset's machine failure label from sensor observations; it does not establish validated 24-hour-ahead forecasting.
- The drift detection module uses a basic statistical approach and requires further evaluation.
- Power BI reads CSV logs and currently depends on manual data refresh.
- The webhook notification mechanism depends on a configured and reachable endpoint.

## 13. Potential Future Enhancements

Further development could extend the prototype in the following areas:

- Replace simulated ingestion with a Kafka-based sensor pipeline.
- Develop a timestamp-aware model for genuine 24-hour-ahead failure prediction.
- Introduce automated dashboard data updates.
- Improve drift detection using more advanced monitoring techniques.
- Add email and SMS notification channels.
- Test reliability and performance under higher data ingestion rates.
- Deploy the application to a cloud-based infrastructure.

## 14. Conclusion

The project brings together several important elements of an industrial machine monitoring solution: sensor data generation, input validation, machine learning-based failure classification, automated risk notifications, dashboard reporting, and containerized execution.

By integrating these components into a single workflow, the implementation demonstrates how machine learning and data engineering techniques can be applied to predictive maintenance scenarios.

## Author

**Ansh Pandey**

- GitHub: [@theanshpandeyy](https://github.com/theanshpandeyy)
- Project Repository: [Predictive Maintenance](https://github.com/theanshpandeyy/Predictive-Maintenance)
