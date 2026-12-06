import logging
import time
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, status, HTTPException, Request
from pydantic import BaseModel, Field
from data import FEATURES
from predict import load_model, load_metrics, predict_data

# Next to this file's folder, so the log lands in the same place from any directory.
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "api.log"


def setup_logging():
    """
    Send the app's log lines to the console and to logs/api.log.
    The file rolls over at 1 MB and keeps 3 old files, so it cannot grow without limit.
    """
    logger = logging.getLogger("api")
    if logger.handlers:  # already set up, for example after a reload
        return logger
    LOG_PATH.parent.mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts: read the model into memory and keep it for every request.
    If the files cannot be read, the server still starts. It logs the real error and answers 503
    until fixed, which is easier to see and debug than a server that never comes up.
    """
    try:
        app.state.model = load_model()
        app.state.metrics = load_metrics()
        logger.info("model loaded")
    except Exception:
        app.state.model = None
        app.state.metrics = None
        logger.exception("the model could not be loaded")
    yield


app = FastAPI(lifespan=lifespan)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One log line per request: the method, the path, the status code and how long it took."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s in %.1f ms", request.method, request.url.path, response.status_code, elapsed_ms)
    return response

class CarData(BaseModel):
    """
    Pydantic BaseModel representing one car.

    Every limit below is the smallest and largest value in the 392 cleaned training cars. A random
    forest cannot extrapolate: outside that range it repeats the nearest thing it saw, so the answer
    would look like a prediction and mean nothing. Pydantic answers 422 instead.

    Attributes:
        cylinders (int): Number of cylinders: 3, 4, 5, 6 or 8, the counts in the data.
        displacement (float): Engine size, 68 to 455.
        horsepower (float): Engine power, 46 to 230.
        weight (float): Weight of the car, 1613 to 5140.
        acceleration (float): Time to accelerate, as in the Auto MPG file, 8 to 24.8.
        model_year (int): Four-digit model year, 1970 to 1982.
        origin (str): usa, europe or japan.
    The Auto MPG file gives no units, so none are stated here.
    """
    cylinders: Literal[3, 4, 5, 6, 8]
    displacement: float = Field(ge=68, le=455)
    horsepower: float = Field(ge=46, le=230)
    weight: float = Field(ge=1613, le=5140)
    acceleration: float = Field(ge=8, le=24.8)
    model_year: int = Field(ge=1970, le=1982)
    origin: Literal["usa", "europe", "japan"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "cylinders": 4, "displacement": 140, "horsepower": 90, "weight": 2264,
                "acceleration": 15.5, "model_year": 1971, "origin": "usa",
            }
        }
    }

class MpgResponse(BaseModel):
    mpg: float

class BatchRequest(BaseModel):
    """Between 1 and 100 cars. Each car is checked by the same CarData rules as a single request."""
    cars: list[CarData] = Field(min_length=1, max_length=100)

class BatchResponse(BaseModel):
    mpg: list[float]  # in the same order as the cars that were sent



"""Modern web apps use a technique named routing. This helps the user remember the URLs.
For instance, instead of having /booking.php they see /booking/. Instead of /account.asp?id=1234/
they’d see /account/1234/."""

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    """Concurrent (multiple tasks can run simultaneously)"""
    return {"status": "healthy"}

@app.get("/health")
async def health(request: Request):
    """
    Is the server ready to answer? "/" says the server is up. This says the model is loaded too.
    Returns 200 when it is ready and 503 when it is not.
    """
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="The model is not loaded.")
    return {"status": "ready", "model_loaded": True}

@app.get("/model")
async def model_info(request: Request):
    """
    What the loaded model is and how well it did on the held-out cars when it was trained.
    Returns:
        The feature names, and train.py's scores: row counts, mae (mean absolute error), the error of
        guessing the average, and r2.
    """
    if request.app.state.metrics is None:
        raise HTTPException(status_code=503, detail="The model is not loaded.")
    return {"features": FEATURES, **request.app.state.metrics}

@app.post("/predict", response_model=MpgResponse)
async def predict_mpg(car: CarData, request: Request):
    """
    Predict a car's miles per gallon from its features.
    Args:
        car (CarData): A CarData object with the seven features.
    Returns:
        MpgResponse: A response object containing:
            - mpg (float): The predicted miles per gallon
    Raises:
        HTTPException: 503 if the model is not loaded. 500 with a fixed message if prediction fails.
            The real error goes to the log, not to the caller: an exception message can hold file
            paths and other things a caller should not see.
    Example:
        POST /predict
        {
            "cylinders": 4,
            "displacement": 140,
            "horsepower": 90,
            "weight": 2264,
            "acceleration": 15.5,
            "model_year": 1971,
            "origin": "usa"
        }
        Response:
        {
            "mpg": 26.4
        }
    """
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="The model is not loaded.")
    try:
        prediction = predict_data(request.app.state.model, [car.model_dump()])
        # One decimal: the model's typical error is about 2 mpg, so more digits mean nothing.
        mpg = round(float(prediction[0]), 1)
        logger.info("predicted %.1f mpg for %s", mpg, car.model_dump())
        return MpgResponse(mpg=mpg)

    except Exception:
        logger.exception("prediction failed for %s", car.model_dump())
        raise HTTPException(status_code=500, detail="Prediction failed. The details are in the server log.")

@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchRequest, request: Request):
    """
    Predict miles per gallon for up to 100 cars in one request.
    One request that carries 100 cars pays the cost of a request once, and the model scores all
    100 rows in one call. 100 separate requests pay it 100 times.
    Args:
        batch (BatchRequest): {"cars": [CarData, ...]}, 1 to 100 cars.
    Returns:
        BatchResponse: {"mpg": [...]}, one number per car, in the order sent.
    Raises:
        HTTPException: 422 if any car breaks a rule (the error names which car, for example
            body.cars.3.origin), 503 if the model is not loaded, 500 with a fixed message if
            prediction fails.
    """
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="The model is not loaded.")
    try:
        predictions = predict_data(request.app.state.model, [car.model_dump() for car in batch.cars])
        mpg = [round(float(p), 1) for p in predictions]
        logger.info("predicted a batch of %d cars, mean %.1f mpg", len(mpg), sum(mpg) / len(mpg))
        return BatchResponse(mpg=mpg)

    except Exception:
        logger.exception("batch prediction failed for %d cars", len(batch.cars))
        raise HTTPException(status_code=500, detail="Prediction failed. The details are in the server log.")
