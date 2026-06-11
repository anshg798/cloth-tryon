# 👗 Virtual Try-On API

> **Enterprise-grade virtual clothing try-on backend.**
> Upload a person photo + a garment photo → get back a photorealistic image of that person wearing the garment.
> Powered by **IDM-VTON** (ECCV 2024) — no paid image-generation API required.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Client Request                         │
│  POST /try-on  {person_image, garment_image, garment_type}  │
└────────────────────────────┬────────────────────────────────┘
                             │
                    ┌────────▼────────┐
                    │  FastAPI Router  │
                    │  Rate Limiter    │
                    │  Input Validator │
                    └────────┬────────┘
                             │
          ┌──────────────────▼──────────────────────┐
          │              IDM-VTON Pipeline            │
          │                                           │
          │  Person ──► AutoMaskGenerator ──► Mask   │
          │                    │                      │
          │  Garment ──► GarmentNet (frozen SDXL)    │
          │                    │                      │
          │             Garment Features              │
          │                    │                      │
          │  (Person + Mask + Features) ──► TryOnNet │
          │                    │      (SDXL + DDIM)  │
          │                    ▼                      │
          │             Result Image                  │
          └──────────────────┬──────────────────────┘
                             │
                    ┌────────▼────────┐
                    │  StorageManager  │
                    │  (local / S3)    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   JSON Response  │
                    │   { image_url }  │
                    └─────────────────┘
```

### Model: IDM-VTON
- **Paper**: [Improving Diffusion Models for Authentic Virtual Try-on in the Wild](https://arxiv.org/abs/2403.05139) — ECCV 2024
- **GitHub**: https://github.com/yisol/IDM-VTON ⭐ 4.6k
- **HuggingFace**: `yisol/IDM-VTON`
- **Masking**: Segformer (`mattmdjaga/segformer_b2_clothes`) for pixel-accurate clothing-region detection
- **No paid API** — 100% open weights, runs on your own GPU/CPU

---

## Quick Start (Local)

### Prerequisites
- Python 3.11+
- ~6 GB disk (model weights)
- 8+ GB RAM (CPU) or 8+ GB VRAM (GPU)

```bash
# 1. Clone & install
git clone https://github.com/your-org/virtual-tryon.git
cd virtual-tryon
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env as needed (DEVICE=cuda if you have a GPU)

# 3. Run
uvicorn app.main:app --reload
# First start downloads ~5 GB of weights from HuggingFace
```

### Test
```bash
curl -X POST http://localhost:8000/try-on \
  -F "person_image=@/path/to/person.jpg" \
  -F "garment_image=@/path/to/garment.jpg" \
  -F "garment_type=upper" \
  -F "num_steps=30" \
  | jq .
```

Response:
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "success",
  "image_url": "https://your-service.onrender.com/outputs/550e8400....png",
  "processing_time_seconds": 18.4
}
```

---

## API Reference

### `POST /try-on`

| Field | Type | Required | Description |
|---|---|---|---|
| `person_image` | File | ✅ | Person photo (JPEG/PNG/WebP, ≤10 MB) |
| `garment_image` | File | ✅ | Garment photo (JPEG/PNG/WebP, ≤10 MB) |
| `garment_type` | string | ❌ | `upper` \| `lower` \| `full` (default: `upper`) |
| `num_steps` | int | ❌ | Diffusion steps 10–50 (default: 30) |
| `guidance_scale` | float | ❌ | CFG scale 1.0–5.0 (default: 2.0) |
| `seed` | int | ❌ | `-1` for random (default: -1) |

### `GET /health`
Returns pipeline status and device info.

### `GET /outputs/{filename}`
Serve a previously generated output image.

---

## Deploy on Render

### Option A: Docker (Recommended)

1. Push this repo to GitHub
2. Go to **Render Dashboard → New → Web Service**
3. Connect your GitHub repo
4. Set **Runtime = Docker**
5. Set environment variables (see `.env.example`)
6. Deploy

> 💡 **Free tier**: Works, but inference takes 3–8 min on CPU. Fine for demos.  
> 💡 **Render Standard ($25/mo)**: ~45–90s on CPU with more RAM.  
> 💡 **GPU instance**: ~15–30s per try-on.

### Option B: render.yaml (Blueprint)

```bash
# Install Render CLI
npm i -g @render.com/cli

# Deploy
render blueprint apply
```

### Environment Variables on Render

| Variable | Value |
|---|---|
| `DEVICE` | `cpu` or `cuda` |
| `MIXED_PRECISION` | `no` (CPU) / `fp16` (GPU) |
| `BASE_URL` | Your Render service URL |
| `HF_TOKEN` | (Optional) HuggingFace token |
| `RATE_LIMIT_RPM` | `20` |

---

## Performance

| Hardware | Inference Time | Notes |
|---|---|---|
| CPU (4 cores, 8 GB RAM) | 3–8 min | Render free/starter |
| T4 GPU (16 GB) | 15–25 sec | Render GPU / RunPod |
| A10G GPU (24 GB) | 8–15 sec | AWS g5 / RunPod |
| A100 GPU (80 GB) | 5–8 sec | Full quality + fp16 |

---

## Free GPU Alternatives to Render

If GPU inference is critical and cost matters:

| Platform | Free Tier | Notes |
|---|---|---|
| **HuggingFace Spaces** (ZeroGPU) | ✅ Free | T4 GPU, 60s timeout, public only |
| **Google Colab** | ✅ Free T4 | Manual, not persistent |
| **Kaggle Notebooks** | ✅ Free T4 | 30h/week, not an API |
| **RunPod** | $0.20/hr spot | On-demand GPU API |
| **Modal** | $30/mo free credit | Serverless GPU, great DX |

For enterprise use, **Modal** or **RunPod** give the best price/performance.

---

## Scaling to Production

### Async Job Queue
For concurrent users, add a task queue:
```
Client → FastAPI → Celery/ARQ → Redis → Worker (GPU) → S3 → Webhook
```

### S3 Storage
Replace `StorageManager` with S3:
```python
import boto3
s3 = boto3.client("s3")
s3.upload_fileobj(image_bytes, BUCKET, key)
url = s3.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": key})
```

### Redis Rate Limiting
Replace the in-memory rate limiter with `redis-py` + sliding window for multi-replica deployments.

---

## Project Structure

```
virtual-tryon/
├── app/
│   ├── main.py              # FastAPI app + routes
│   ├── config.py            # Settings (env vars)
│   ├── tryon.py             # TryOnPipeline public interface
│   ├── pipeline_loader.py   # IDM-VTON + masking model loader
│   ├── schemas.py           # Pydantic request/response models
│   ├── middleware.py        # Rate limiting
│   └── storage.py           # Output image storage + TTL cleanup
├── tests/
│   └── test_api.py          # pytest test suite
├── Dockerfile
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## License

The application code in this repo is MIT licensed.

**Model weights**: IDM-VTON is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — **non-commercial use only**. For commercial deployment, contact the model authors or use an alternative model (OOTDiffusion, CatVTON) and verify their licenses.
