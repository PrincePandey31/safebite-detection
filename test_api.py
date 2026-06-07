import requests
import json
import sys

API_URL = "https://YOUR_SPACE_NAME.hf.space"

def test_health():
    print(" Testing /health endpoint...")
    resp = requests.get(f"{API_URL}/health")
    print(f"   Status : {resp.status_code}")
    print(f"   Result : {resp.json()}\n")

def test_classes():
    print("Testing /classes endpoint...")
    resp = requests.get(f"{API_URL}/classes")
    data = resp.json()
    print(f"   Total classes : {data['count']}")
    print(f"   Classes       : {list(data['classes'].values())}\n")

def test_detect(image_path, confidence=0.5):
    print(f"Testing /detect with: {image_path}")
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{API_URL}/detect",
            files  = {"file": f},
            params = {"confidence": confidence}
        )
    data = resp.json()
    print(f"   Total detections : {data['total_detections']}")
    for det in data["detections"]:
        print(f"   → {det['class']:20s} confidence: {det['confidence']:.2f}")
    print()

if __name__ == "__main__":
    test_health()
    test_classes()

   
    if len(sys.argv) > 1:
        test_detect(sys.argv[1])
    else:
        print("To test detection: python test_api.py path/to/image.jpg")
