import requests
import json

url = "http://localhost:8000/predict"
data = [{
    "feature_0": 1.0, "feature_1": 0.5, "feature_2": -1.0, "feature_3": 0.0, 
    "feature_4": 1.0, "feature_5": 0.0, "feature_6": 0.0, "feature_7": 0.0, 
    "feature_8": 0.0, "feature_9": 0.0, "feature_10": 0.0, "feature_11": 0.0, 
    "feature_12": 0.0, "feature_13": 0.0, "feature_14": 0.0, "feature_15": 0.0, 
    "feature_16": 0.0, "feature_17": 0.0, "feature_18": 0.0, "feature_19": 0.0, 
    "category": "A"
}]

try:
    response = requests.post(url, json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")
