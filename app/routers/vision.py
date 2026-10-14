from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.auth import require_api_key
from app.core.storage import log_visit
from app.schemas import FaceRecognitionResponse, ProductClassificationResponse
from app.services.cv_service import decode_image_bytes
from app.services.pipeline import pipeline

router = APIRouter(tags=["Computer Vision"])

recognize_face_file = File(..., description="Image containing a customer's face")
classify_product_file = File(..., description="Product image to classify")


@router.post("/recognize-face", response_model=FaceRecognitionResponse, dependencies=[Depends(require_api_key)])
async def recognize_face(file: UploadFile = recognize_face_file):
    contents = await file.read()
    try:
        img = decode_image_bytes(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    recognized, customer_id, distance, message = pipeline.face_recognizer.detect_and_recognize(img)
    log_visit(customer_id, recognized, distance)

    return FaceRecognitionResponse(
        recognized=recognized,
        customer_id=customer_id,
        confidence=distance,
        message=message,
    )


@router.post("/classify-product", response_model=ProductClassificationResponse, dependencies=[Depends(require_api_key)])
async def classify_product(file: UploadFile = classify_product_file):
    contents = await file.read()
    try:
        img = decode_image_bytes(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    category, confidence, all_scores = pipeline.product_classifier.predict(img)

    return ProductClassificationResponse(
        category=category,
        confidence=confidence,
        all_scores=all_scores,
    )
