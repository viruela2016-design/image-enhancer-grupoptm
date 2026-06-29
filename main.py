import os
import replicate
import httpx
import base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import asyncio
import uuid
from pathlib import Path

app = FastAPI(title="GrupoPTM Image Enhancer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")


async def enhance_image(image_path: Path, mode: str) -> dict:
    """Process a single image with Replicate API"""
    
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    image_b64 = base64.b64encode(image_data).decode()
    image_uri = f"data:image/jpeg;base64,{image_b64}"
    
    try:
        if mode == "upscale":
            # Real-ESRGAN x4 upscaling
            output = replicate.run(
                "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b",
                input={
                    "image": image_uri,
                    "scale": 4,
                    "face_enhance": False
                }
            )
        elif mode == "upscale_faces":
            # Real-ESRGAN + face enhancement
            output = replicate.run(
                "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b",
                input={
                    "image": image_uri,
                    "scale": 4,
                    "face_enhance": True
                }
            )
        elif mode == "restore":
            # GFPGAN face restoration / general enhancement
            output = replicate.run(
                "tencentarc/gfpgan:9283608cc6b7be6b65a8e44983db012355fde4132009bf99d976b2f0896856a3",
                input={
                    "img": image_uri,
                    "version": "v1.4",
                    "scale": 2
                }
            )
        else:
            output = replicate.run(
                "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b",
                input={
                    "image": image_uri,
                    "scale": 4,
                    "face_enhance": False
                }
            )

        # Download the output image
        output_url = str(output)
        async with httpx.AsyncClient() as client:
            response = await client.get(output_url, timeout=60)
            
        output_filename = f"{uuid.uuid4()}_enhanced.jpg"
        output_path = OUTPUT_DIR / output_filename
        
        with open(output_path, "wb") as f:
            f.write(response.content)
        
        return {
            "success": True,
            "original": str(image_path),
            "enhanced": f"/outputs/{output_filename}",
            "download_url": f"/outputs/{output_filename}"
        }
        
    except Exception as e:
        return {
            "success": False,
            "original": str(image_path),
            "error": str(e)
        }


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("templates/index.html", "r") as f:
        return f.read()


@app.post("/enhance")
async def enhance_images(
    files: List[UploadFile] = File(...),
    mode: str = Form("upscale")
):
    if not REPLICATE_API_TOKEN:
        raise HTTPException(status_code=500, detail="REPLICATE_API_TOKEN no configurado")
    
    os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN
    
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Máximo 20 imágenes por lote")
    
    # Save uploaded files
    saved_paths = []
    for file in files:
        if not file.content_type.startswith("image/"):
            continue
        filename = f"{uuid.uuid4()}_{file.filename}"
        path = UPLOAD_DIR / filename
        content = await file.read()
        with open(path, "wb") as f:
            f.write(content)
        saved_paths.append(path)
    
    if not saved_paths:
        raise HTTPException(status_code=400, detail="No se recibieron imágenes válidas")
    
    # Process all images concurrently
    tasks = [enhance_image(path, mode) for path in saved_paths]
    results = await asyncio.gather(*tasks)
    
    return JSONResponse({
        "total": len(results),
        "success": sum(1 for r in results if r.get("success")),
        "results": results
    })


@app.get("/health")
async def health():
    return {"status": "ok", "token_configured": bool(REPLICATE_API_TOKEN)}
