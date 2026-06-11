"""
Quick manual test script.
Usage: python test_tryon.py path/to/person.jpg path/to/garment.jpg
"""

import sys
import base64
import requests
from PIL import Image
import io

def test_tryon(person_path: str, garment_path: str, garment_type: str = "upper"):
    url = "http://localhost:8000/try-on"

    print(f"Sending request...")
    print(f"  Person : {person_path}")
    print(f"  Garment: {garment_path}")
    print(f"  Type   : {garment_type}")
    print()

    with open(person_path, "rb") as p, open(garment_path, "rb") as g:
        resp = requests.post(
            url,
            files={
                "person_image":  ("person.jpg",  p, "image/jpeg"),
                "garment_image": ("garment.jpg", g, "image/jpeg"),
            },
            data={
                "garment_type": garment_type,
                "num_steps":    "20",
            },
            timeout=120,
        )

    if resp.status_code != 200:
        print(f"Error {resp.status_code}: {resp.text}")
        return

    data = resp.json()
    print(f"Status  : {data['status']}")
    print(f"Time    : {data['processing_time_seconds']}s")
    print(f"ID      : {data['request_id']}")

    # Decode base64 and save result image next to this script
    raw = base64.b64decode(data["image_base64"])
    result_img = Image.open(io.BytesIO(raw))
    output_path = "result.png"
    result_img.save(output_path)
    print(f"Result saved → {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python test_tryon.py <person_image> <garment_image> [upper|lower|full]")
        sys.exit(1)

    person  = sys.argv[1]
    garment = sys.argv[2]
    gtype   = sys.argv[3] if len(sys.argv) > 3 else "upper"
    test_tryon(person, garment, gtype)
