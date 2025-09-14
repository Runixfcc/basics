from fastapi.testclient import TestClient
import sys
import os

# Add path to the app
sys.path.append(os.path.join(os.path.dirname(__file__), 'web_app'))

from app import app

client = TestClient(app)

# Test the home page
response = client.get("/")
print(f"Status code: {response.status_code}")
print(f"Content type: {response.headers.get('content-type')}")
print(f"Response length: {len(response.text)}")

# Check for specific text
print(f"Contains 'Jolyn Bolsyn': {'Jolyn Bolsyn' in response.text}")
print(f"Contains 'РЕВОЛЮЦИЯ': {'РЕВОЛЮЦИЯ' in response.text}")
print(f"Contains 'АНАЛИЗЕ': {'АНАЛИЗЕ' in response.text}")
print(f"Contains 'АВТОМОБИЛЕЙ': {'АВТОМОБИЛЕЙ' in response.text}")

# Print first 500 characters to see what's actually there
print("\nFirst 500 characters:")
print(response.text[:500])

# Look for any Russian text
import re
russian_text = re.findall(r'[а-яё]+', response.text, re.IGNORECASE)
print(f"\nFound Russian words: {russian_text[:10]}")