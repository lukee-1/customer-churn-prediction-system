import requests

# Test the prediction API
url = "http://localhost:8000/api/v1/predictions/predict"
headers = {"Content-Type": "application/json"}
data = {
    "customer_data": {
        "age": 45,
        "tenure": 24,
        "monthly_charges": 89.99,
        "total_charges": 2159.76,
        "num_services": 3,
        "support_tickets": 1,
        "days_since_last_login": 7,
        "gender": "Female",
        "senior_citizen": "No",
        "partner": "Yes",
        "dependents": "No",
        "phone_service": "Yes",
        "multiple_lines": "Yes",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "Yes",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "No",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check"
    },
    "include_explanation": True
}

try:
    response = requests.post(url, headers=headers, json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")
