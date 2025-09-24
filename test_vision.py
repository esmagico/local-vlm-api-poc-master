#!/usr/bin/env python3
"""
Test script for vision API endpoints
"""
import requests
import base64
import json

BASE_URL = "http://localhost:8000"
USERNAME = "admin"
PASSWORD = "secret"

def get_auth_token():
    """Get authentication token"""
    response = requests.post(f"{BASE_URL}/auth/token", 
                           data={"username": USERNAME, "password": PASSWORD})
    if response.status_code == 200:
        return response.json()["access_token"]
    else:
        raise Exception(f"Authentication failed: {response.text}")

def test_vision_with_url():
    """Test vision API with image URL"""
    token = get_auth_token()
    headers = {"Authorization": f"Bearer {token}"}
    
    payload = {
        "system_prompt": "You are a helpful assistant that can analyze images.",
        "user_prompt": "What do you see in this image?",
        "images": [
            {
                "type": "url",
                "data": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
            }
        ]
    }
    
    response = requests.post(f"{BASE_URL}/chat/vision/completions", 
                           json=payload, headers=headers)
    
    if response.status_code == 200:
        print("Vision API with URL - Success:")
        print(response.json()["content"])
    else:
        print(f"Vision API with URL - Error: {response.text}")

def test_vision_with_local_image():
    """Test vision API with local image file"""
    token = get_auth_token()
    headers = {"Authorization": f"Bearer {token}"}
    
    # Read local image and encode to base64
    try:
        with open("epic-logo.jpg", "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        
        payload = {
            "system_prompt": "You are a helpful assistant that can analyze images.",
            "user_prompt": "Describe this logo in detail.",
            "images": [
                {
                    "type": "base64",
                    "data": image_data
                }
            ]
        }
        
        response = requests.post(f"{BASE_URL}/chat/vision/completions", 
                               json=payload, headers=headers)
        
        if response.status_code == 200:
            print("\nVision API with base64 - Success:")
            print(response.json()["content"])
        else:
            print(f"\nVision API with base64 - Error: {response.text}")
            
    except FileNotFoundError:
        print("\nLocal image file 'epic-logo.jpg' not found. Skipping base64 test.")

def test_vision_upload():
    """Test vision API with file upload"""
    token = get_auth_token()
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        with open("epic-logo.jpg", "rb") as image_file:
            files = {"images": ("epic-logo.jpg", image_file, "image/jpeg")}
            data = {
                "system_prompt": "You are a helpful assistant that can analyze images.",
                "user_prompt": "What's in this uploaded image?"
            }
            
            response = requests.post(f"{BASE_URL}/chat/vision/upload", 
                                   files=files, data=data, headers=headers)
            
            if response.status_code == 200:
                print("\nVision API with upload - Success:")
                print(response.json()["content"])
            else:
                print(f"\nVision API with upload - Error: {response.text}")
                
    except FileNotFoundError:
        print("\nLocal image file 'epic-logo.jpg' not found. Skipping upload test.")

def test_list_models():
    """Test listing models to see vision model info"""
    token = get_auth_token()
    headers = {"Authorization": f"Bearer {token}"}
    
    response = requests.get(f"{BASE_URL}/chat/models", headers=headers)
    
    if response.status_code == 200:
        print("\nAvailable models:")
        models = response.json()
        for model in models:
            vision_status = "Vision" if model.get("is_vision", False) else "Text-only"
            loaded_status = "Loaded" if model["loaded"] else "Not loaded"
            print(f"- {model['name']} ({vision_status}, {loaded_status})")
    else:
        print(f"\nError listing models: {response.text}")

if __name__ == "__main__":
    print("Testing Vision API endpoints...")
    
    # First list models
    test_list_models()
    
    # Test different vision endpoints
    test_vision_with_url()
    test_vision_with_local_image()
    test_vision_upload()
    
    print("\nTesting complete!")
