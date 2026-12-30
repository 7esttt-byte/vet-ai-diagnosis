"""
FastAPI Server for AI Diagnosis
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
from vet_diagnosis import XRayAnalyzer, LabAnalyzer

app = FastAPI(
    title="AI Veterinary Diagnosis API",
    description="AI-powered diagnosis system for veterinary medicine",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize analyzers
xray_analyzer = XRayAnalyzer()
lab_analyzer = LabAnalyzer()


class LabResultsInput(BaseModel):
    results: dict


@app.get("/")
def root():
    return {"message": "AI Veterinary Diagnosis API", "version": "1.0.0"}


@app.post("/analyze/xray")
async def analyze_xray(file: UploadFile = File(...)):
    """
    Analyze X-ray image
    """
    try:
        # Save uploaded file temporarily
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        # Analyze
        result = xray_analyzer.predict(temp_path)

        # Clean up
        os.remove(temp_path)

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/lab")
async def analyze_lab(input_data: LabResultsInput):
    """
    Analyze lab results
    """
    try:
        result = lab_analyzer.analyze_results(input_data.results)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
