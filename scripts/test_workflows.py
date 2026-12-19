import requests
import json
import time
import os

BASE_URL = "http://127.0.0.1:8000/api"

# We will use test_satellite.jpg if available, or create dummy images.
test_img = "test_satellite.jpg"
if not os.path.exists(test_img):
    with open(test_img, "wb") as f:
        # write a valid tiny jpeg
        f.write(b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' ",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xdb\x00C\x01\t\t\t\x0c\x0b\x0c\x18\r\r\x182!\x1c!22222222222222222222222222222222222222222222222222\xff\xc0\x00\x11\x08\x00\x01\x00\x01\x03\x01"\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04\x04\x00\x00\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa\x07"q\x142\x81\x91\xa1\x08#B\xb1\xc1\x15R\xd1\xf0$3br\x82\t\n\x16\x17\x18\x19\x1a%&\'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff\xc4\x00\x1f\x01\x00\x03\x01\x01\x01\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x11\x00\x02\x01\x02\x04\x04\x03\x04\x07\x05\x04\x04\x00\x01\x02\x00\x00\x01\x02\x03\x11\x04\x05!1\x06\x12AQ\x07aq\x13"2\x81\x08\x14B\x91\xa1\xb1\xc1\t#3R\xf0\x15br\xd1\n\x16$4\xe1%\xf1\x17\x18\x19\x1a&\'()*56789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00?\x00\xfd\xfc\xa2\x8a(\xa0\x0f\xff\xd9')

def upload_image(filepath):
    with open(filepath, "rb") as f:
        files = {"file": f}
        resp = requests.post(f"{BASE_URL}/upload", files=files, timeout=10)
        resp.raise_for_status()
        return resp.json()["image_id"]

def run_query(img1_id, query, img2_id=None):
    payload = {
        "query": query,
        "image_id": img1_id
    }
    if img2_id:
        payload["image_ids"] = [img1_id, img2_id]
        
    resp = requests.post(f"{BASE_URL}/query", json=payload, timeout=20)
    if resp.status_code != 200:
        print(f"Error {resp.status_code}: {resp.text}")
        return None
    return resp.json()

def test_workflows():
    try:
        requests.get("http://127.0.0.1:8000/api/health", timeout=2)
    except requests.exceptions.ConnectionError:
        import pytest
        pytest.skip("Live backend server at 127.0.0.1:8000 is not running; skipping live HTTP script test.")
    print("Uploading test image 1...")
    img1_id = upload_image(test_img)
    print("Uploading test image 2...")
    img2_id = upload_image(test_img)

    workflows = [
        {"name": "1. Single-image Land Cover", "query": "Classify this land cover.", "img1": img1_id, "img2": None},
        {"name": "2. Single-image VQA", "query": "What buildings can you see?", "img1": img1_id, "img2": None},
        {"name": "3. Bi-temporal change analysis", "query": "Detect changes between before and after.", "img1": img1_id, "img2": img2_id},
        {"name": "4. Optical-SAR joint reasoning", "query": "Analyse optical and SAR features.", "img1": img1_id, "img2": img2_id},
        {"name": "5. Grounding", "query": "Draw bounding boxes around the planes.", "img1": img1_id, "img2": None},
    ]

    results = []
    for wf in workflows:
        print(f"\nRunning {wf['name']}...")
        start = time.time()
        res = run_query(wf["img1"], wf["query"], wf["img2"])
        elapsed = time.time() - start
        
        if res:
            trace = res.get("metadata", {}).get("execution_trace", {})
            results.append({
                "workflow": wf["name"],
                "status": "PASS",
                "time": f"{elapsed:.2f}s",
                "answer_snippet": res.get("answer", "")[:50] + "...",
                "query_type": res.get("query_type"),
            })
            print(f"PASS: {res.get('query_type')} - {res.get('answer', '')[:60]}")
        else:
            results.append({
                "workflow": wf["name"],
                "status": "FAIL",
                "time": f"{elapsed:.2f}s"
            })
            print("FAIL")

    print("\n--- RESULTS ---")
    for r in results:
        print(r)

if __name__ == "__main__":
    test_workflows()
