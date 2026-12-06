from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel
from predict import predict_data


app = FastAPI()

class CarData(BaseModel):
    """
    Pydantic BaseModel representing one car.

    Attributes:
        cylinders (int): Number of cylinders.
        displacement (float): Engine size.
        horsepower (float): Engine power.
        weight (float): Weight of the car.
        acceleration (float): Time to accelerate, as in the Auto MPG file.
        model_year (int): Four-digit model year, 1970 to 1982 in the data.
        origin (str): usa, europe or japan.
    The Auto MPG file gives no units, so none are stated here.
    """
    cylinders: int
    displacement: float
    horsepower: float
    weight: float
    acceleration: float
    model_year: int
    origin: str

class MpgResponse(BaseModel):
    mpg: float



"""Modern web apps use a technique named routing. This helps the user remember the URLs.
For instance, instead of having /booking.php they see /booking/. Instead of /account.asp?id=1234/
they’d see /account/1234/."""

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    """Concurrent (multiple tasks can run simultaneously)"""
    return {"status": "healthy"}

@app.post("/predict", response_model=MpgResponse)
async def predict_mpg(car: CarData):
    """
    Predict a car's miles per gallon from its features.
    Args:
        car (CarData): A CarData object with the seven features.
    Returns:
        MpgResponse: A response object containing:
            - mpg (float): The predicted miles per gallon
    Raises:
        HTTPException: Returns a 500 status code with error details if prediction fails.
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
            "mpg": 26.365
        }
    """
    try:
        prediction = predict_data([car.model_dump()])
        return MpgResponse(mpg=float(prediction[0]))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
