"""
Quick test script to verify the system works locally.
"""
import requests
import json
import time

def test_api_health():
    """Test API health endpoint."""
    try:
        response = requests.get("http://localhost:8000/api/v1/predictions/health", timeout=5)
        if response.status_code == 200:
            print("✅ API Health Check: PASSED")
            return True
        else:
            print(f"❌ API Health Check: FAILED (Status: {response.status_code})")
            return False
    except Exception as e:
        print(f"❌ API Health Check: FAILED ({e})")
        return False

def test_prediction():
    """Test prediction endpoint."""
    try:
        customer_data = {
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
        }
        
        response = requests.post(
            "http://localhost:8000/api/v1/predictions/predict",
            json={"customer_data": customer_data, "include_explanation": True},
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Prediction Test: PASSED")
            print(f"   Prediction: {data.get('prediction', 'N/A')}")
            print(f"   Probability: {data.get('probability', 'N/A'):.3f}")
            return True
        else:
            print(f"❌ Prediction Test: FAILED (Status: {response.status_code})")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Prediction Test: FAILED ({e})")
        return False

def test_dashboard():
    """Test dashboard accessibility."""
    try:
        response = requests.get("http://localhost:8501", timeout=5)
        if response.status_code == 200:
            print("✅ Dashboard Test: PASSED")
            return True
        else:
            print(f"❌ Dashboard Test: FAILED (Status: {response.status_code})")
            return False
    except Exception as e:
        print(f"❌ Dashboard Test: FAILED ({e})")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Customer Churn Prediction System")
    print("=" * 50)
    
    # Wait for services to start
    print("⏳ Waiting for services to start...")
    time.sleep(5)
    
    # Run tests
    tests = [
        ("API Health", test_api_health),
        ("Prediction", test_prediction),
        ("Dashboard", test_dashboard)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 Testing {test_name}...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready!")
    else:
        print("⚠️  Some tests failed. Check the logs above.")
    
    return passed == total

if __name__ == "__main__":
    main()
