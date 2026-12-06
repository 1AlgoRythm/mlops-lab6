# FastAPI Lab 1 – An API That Predicts Fuel Economy

An API is a program that waits for requests over the network and answers them. This repo takes the
course's FastAPI Lab 1, which serves a small flower-classifying model through one endpoint, and turns
it into a service that predicts a car's miles per gallon (mpg) from seven facts about the car. It
refuses requests the model cannot answer sensibly, loads the model once, keeps a log, tells you whether
it is ready, scores up to 100 cars in one request, and comes with a script that measures all of it.

The model is a random forest trained on the UCI Auto MPG data, cleaned (see [Data](#data)). On 118 cars
it never saw, it is off by 2.06 mpg on average. Always guessing the average is off by 7.34.

Based on `Labs/API_Labs/FastAPI_Labs` from https://github.com/raminmohammadi/MLOps (MLOps, DADS 7305,
Northeastern University). The first commit in this repo is that lab, unchanged.

## Contents

- [Overview](#overview)
- [How the changes map to the lab](#how-the-changes-map-to-the-lab)
- [What the run shows](#what-the-run-shows)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Data](#data)
- [Project Structure](#project-structure)
- [Changes From the Upstream Lab](#changes-from-the-upstream-lab)
- [Measurements](#measurements)
- [Known Limitations](#known-limitations)
- [Lessons Learned](#lessons-learned)

## Overview

The upstream lab trains a decision tree on the 150 Iris flowers, saves it, and serves it with FastAPI
and uvicorn through `GET /` and `POST /predict`. This repo keeps that shape and changes what a real
service needs: what it accepts, what it does when something goes wrong, how it starts, and how you can
see what it is doing.

| Endpoint | What it does |
|---|---|
| `GET /` | The lab's own check that the server is up |
| `GET /health` | 200 when the model is loaded, 503 when it is not |
| `GET /model` | The feature names and the scores from training |
| `POST /predict` | One car in, one mpg out |
| `POST /predict/batch` | 1 to 100 cars in, one mpg per car out, in the same order |
| `GET /docs` | FastAPI's own page for trying every endpoint in a browser |

| Part | What happens |
|---|---|
| `src/train.py` | Trains the forest, saves it to `model/`, and writes the held-out scores next to it |
| `src/main.py` | The server: checks each request, loads the model once, logs, and answers |
| `src/predict.py` | Reads the saved model and turns cars into predictions |
| `scripts/measure.py` | Measures a running server: refusals, one request, batch against single, and load |

## How the changes map to the lab

The upstream lab teaches six things: reading a request body, converting its values, validating them,
handling errors, running handlers with `async`, and the `/docs` page. The course's Session 2 slides pair
the API lab with "add logging to your pipeline". Each row says what this repo did with one of them and
where the evidence is.

| The lab teaches | What this repo does with it | Evidence |
|---|---|---|
| **Pydantic models read and check the request body** | `CarData` has seven fields. A batch request is a list of `CarData`, so every car is checked by the same rules and an error names the car (`body.cars.3.origin`) | [Each change](#each-change-on-the-auto-mpg-model), Batch row |
| **Validation: a bad request gets a 422** | Every number is limited to the range in the training data, and `cylinders` and `origin` are fixed sets. The Iris API answered 200 for -50 and 1,000,000,000 | [The lab as handed out](#the-lab-as-handed-out-iris) and Request checks row |
| **Conversion: Pydantic turns `"5.1"` into a float** | Still true for the number fields. `"2264"` for `weight` and `"1971"` for `model_year` are accepted, `"heavy"` gets a 422, and `1971.5` for `model_year` is refused. `cylinders` is a fixed set, so the text `"4"` is refused while `4.0` is accepted | Tested on 2026-12-05 against the final code |
| **Error handling with `HTTPException`** | 503 when the model is not loaded, 500 with a fixed message when a prediction fails, and the real error goes to the log | Errors row |
| **`async` handlers** | Measured against plain `def` and extra worker processes. `async def` stays: it has the higher throughput, though `/health` waits behind a prediction | [Handler type and worker processes](#handler-type-and-worker-processes) |
| **The `/docs` page** | The model carries an example, so "Try it out" is pre-filled. Two new screenshots | [What the run shows](#what-the-run-shows) |
| **Logging (Session 2 slides)** | One line per request and per prediction, to the console and a rolling file | Logging row |

Some changes go past those six. The model and data are different from the repo's (the course asks that
a lab differs from the repo, for example by a different dataset or model). `/health` and `/model` and the
batch endpoint are my own additions, under the Session 2 slide's "Assignment 2: Create a API of your
choice" (the slide's own wording).

## What the run shows

The training scores, from `model/metrics.json`, on 118 held-out cars (274 trained on):

| Measure | Value |
|---|---|
| Mean absolute error | 2.055 mpg |
| Error when always guessing the training average | 7.343 mpg |
| R squared | 0.854 |

A request and its answer:

```
POST /predict
{"cylinders": 4, "displacement": 140, "horsepower": 90, "weight": 2264,
 "acceleration": 15.5, "model_year": 1971, "origin": "usa"}

200  {"mpg": 26.4}
```

The page FastAPI builds for the new API, with the example above filled in and run:

![The docs page](assets/docs_auto_mpg.png)

![Running POST /predict from the docs page](assets/predict_response_auto_mpg.png)

## Requirements

- Python 3.12. Tested on 3.12.15 on macOS. Other Python versions and other systems were not tried.
- The packages in `requirements.txt`, all pinned: `scikit-learn==1.5.1`, `fastapi[all]==0.111.1`
  (which brings uvicorn and httpx) and `pandas==3.1.2`.

## Installation

```bash
git clone https://github.com/1AlgoRythm/mlops-lab6.git
cd mlops-lab6
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

The repo already holds a trained model, so you can serve straight away. Run these from the repo root.

```bash
uvicorn main:app --app-dir src            # serve on http://127.0.0.1:8000
```

Then open http://127.0.0.1:8000/docs, or use curl:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"cylinders": 4, "displacement": 140, "horsepower": 90, "weight": 2264,
       "acceleration": 15.5, "model_year": 1971, "origin": "usa"}'
```

Other commands:

```bash
python src/train.py                       # retrain; rewrites model/ (the result is the same every time)
python src/clean_data.py                  # rebuild data/auto_mpg_clean.csv from the raw file
python scripts/measure.py                 # with the server running; add a URL for another port
```

Every request and every prediction is also written to `logs/api.log`, which Git ignores. `--reload`
works as in the lab and is for development only.

## Data

The data is the Auto MPG file from the UCI Machine Learning Repository: city-cycle fuel use for
cars from 1970 to 1982. The raw file is kept untouched in `data/raw/auto_mpg_uci.csv`. Credit:
Quinlan, R. (1993). Auto MPG. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H.
Licence: CC BY 4.0. It is the same file, cleaned the same way, as in my Docker lab.

`src/clean_data.py` writes `data/auto_mpg_clean.csv`. What it changes:

- **398 rows become 392.** Six rows have no horsepower. They are dropped instead of filled in.
- **Car names:** the raw file wrote commas where spaces belong ("ford,pinto"). They are now spaces.
- **Make:** a new column holds the first word of the name. 15 rows had spelling slips or short
  forms and were fixed: `chevroelt` and `chevy` to `chevrolet`, `maxda` to `mazda`, `toyouta` to
  `toyota`, `vokswagen` and `vw` to `volkswagen`, `mercedes` to `mercedes-benz`.
- **Origin:** the codes 1, 2 and 3 become `usa`, `europe` and `japan`. The UCI file does not define
  the codes. These labels were checked against the makes under each code (Ford and Chevrolet under 1,
  Volkswagen and Peugeot under 2, Toyota and Datsun under 3).
- **Model year:** 70 to 82 become 1970 to 1982.
- **Checks before writing:** no missing values, no duplicate rows, mpg between 5 and 60.

The UCI file gives no units. The model does not need them, so none are stated here.
`make` and `car_name` are kept for people to read and are not used to train.

The API's limits come from this file. Each number must lie between the smallest and largest value
among the 392 cars, because a random forest cannot extrapolate: outside what it has seen it repeats
the nearest thing it saw, and the answer looks like a prediction but means nothing.

| Field | Accepted |
|---|---|
| `cylinders` | 3, 4, 5, 6 or 8 |
| `displacement` | 68 to 455 |
| `horsepower` | 46 to 230 |
| `weight` | 1613 to 5140 |
| `acceleration` | 8 to 24.8 |
| `model_year` | 1970 to 1982 |
| `origin` | `usa`, `europe` or `japan` (lower case) |

## Project Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── api_response.png          the lab's screenshots of the Iris API, as handed out
│   ├── docs.png
│   ├── docs_auto_mpg.png         the same page for this API
│   └── predict_response_auto_mpg.png
├── data/
│   ├── auto_mpg_clean.csv        what the model trains on
│   └── raw/auto_mpg_uci.csv      as downloaded, untouched
├── model/
│   ├── auto_mpg_model.joblib     the trained model (2.1 MB)
│   └── metrics.json              the held-out scores
├── scripts/
│   └── measure.py
└── src/
    ├── __init__.py
    ├── clean_data.py
    ├── data.py                   loads and splits the data
    ├── main.py                   the server
    ├── predict.py                loads the model and predicts
    └── train.py
```

## Changes From the Upstream Lab

### Fixed

- **The README's run command did not work.** Step 3 said `uvicorn app:main --reload`. It fails with
  `Could not import module "app"`. The lab's own later section had the right form, `main:app`.
- **Paths depended on the folder you ran from.** `train.py` and `predict.py` opened `../model/...`, so
  `python src/train.py` from the repo root failed with `FileNotFoundError`. They now find the model
  next to the code.
- **A request the model should refuse got an answer.** Iris measurements of -50 and 1,000,000,000 came
  back as a normal class. Now each field has a limit (see [Data](#data)).
- **A missing model file leaked a file path.** The 500 error's message held the path. Now the answer
  is a fixed 503 or 500 message, and the detail goes to the log.

### Added

- **The Auto MPG data and its cleaning script** (`data/`, `src/clean_data.py`).
- **Request checks.** Limits on every number, a fixed set of cylinder counts and origins, and an
  example that the docs page fills in for you.
- **A model that loads once.** `lifespan` reads it when the server starts. The server also starts if
  the file is missing or broken: it logs the error and answers 503 until fixed.
- **Logging.** One line per request (method, path, status, milliseconds) and one per prediction, to the
  console and to `logs/api.log`, which rolls over at 1 MB and keeps 3 old files.
- **`GET /health` and `GET /model`.**
- **`POST /predict/batch`.** Up to 100 cars. A bad car is reported by position, for example
  `body.cars.3.origin`.
- **`scripts/measure.py`**, which produced every number in [Measurements](#measurements).
- **`.gitignore`** and two new screenshots.

### Changed

- **The model.** A decision tree on Iris (a class, 0, 1 or 2) became a random forest of 100 trees that
  predicts mpg, a number, rounded to 0.1 because the typical error is about 2 mpg. Origin is turned
  into one 0/1 column per origin inside the saved model, so the server needs no separate step. The
  split is the lab's own: 30% held out, seed 12. A forest was chosen because it handles numbers on very
  different scales without rescaling them and needed no tuning to beat guessing the average. The
  settings (100 trees, seed 12) were not tuned, so the 2.06 mpg error is a starting point.
- **`train.py` writes `metrics.json`** next to the model. The old `iris_model.pkl` is gone.
- **`requirements.txt`** gains `pandas`.
- **The Iris screenshots stay** in `assets/` because the kept lab text below still shows them.

## Measurements

One Mac with 10 cores, Python 3.12.15, one server process unless it says otherwise. Each timing is
one run unless it says three. The numbers for earlier commits came from throwaway scripts that sent the
same requests. `scripts/measure.py` is the same test in one file, and was run on the last commit.

### The lab as handed out (Iris)

| Check | Result |
|---|---|
| `uvicorn app:main --reload`, as the README says | Fails: `Could not import module "app"` |
| `python train.py` from `src/` | Works. The saved model comes out byte for byte the same |
| `python src/train.py` from the repo root | `FileNotFoundError` |
| 500 valid requests, one after another | Median 0.42 ms, p95 0.64 ms. The 2 KB model is read on every request |
| `sepal_length` -50 and `sepal_width` 1,000,000,000 | 200, class 0 |
| Text where a number goes | 422 |
| 3 of the 4 fields missing | 422, with 3 errors |
| Model file missing | 500, and the message names `../model/iris_model.pkl` |

### Each change, on the Auto MPG model

| Change | Before | After |
|---|---|---|
| Request checks | Origin `mars`: 200 and 26.23 mpg. 50 cylinders, weight -5, horsepower 1,000,000, year 1850: 200 and 26.26 mpg | Both 422, naming the field and the allowed values. All five ranges were checked at their exact edges against the data: the edge value passes, one step beyond fails |
| Load the model once | Median 7.64 ms, p95 8.45 ms per request. The 2.1 MB model was read each time | Median 1.66 ms, p95 1.92 ms |
| Logging | Median 1.66 ms | Median 1.98 ms, so about 0.3 ms per request. 502 successful predictions wrote 502 prediction lines, and 4 refused requests wrote 4 lines. During the fresh-clone run the file passed 1 MB and rolled over: `api.log.1` appeared |
| Errors | Model file missing: 500 with the server's file path in the message | Missing file, a corrupt file and a prediction that raises: a fixed message (503 or 500). The real error is in the log. No path or secret text reached the response in any of the three |
| Batch of 100 cars | 100 single requests: median 198 to 208 ms | One request: median 2.8 to 2.9 ms, about 70 times less. The 100 answers equal the 100 single answers, in order |

In the last row, one request of one car took 1.9 to 2.0 ms in the final runs, and the whole batch of 100
took 2.8 to 2.9 ms, so each extra car in a batch costs well under 0.1 ms.

### Handler type and worker processes

`POST /predict` as `async def` (the lab's choice), as plain `def`, and `async def` behind more worker
processes. 16 requests at a time, 2,400 predictions, three runs each. `/health` was asked every 20 ms
during the load. Idle, it takes 0.34 ms at the median (300 requests, p95 0.47 ms).

| Setup | Predictions a second | One prediction, median / p95 | `/health`, median |
|---|---|---|---|
| `async def`, one process (kept) | 540, 549, 554 | 28 to 29 ms / 31 to 34 ms | 18 to 19 ms |
| plain `def`, one process | 419, 419, 423 | 37 to 38 ms / 52 to 53 ms | 11 to 12 ms |
| `async def`, 2 workers | 737, 930, 719 | 11 to 16 ms / 22 to 64 ms | 10 to 13 ms |
| `async def`, 4 workers | 648, 626, 649 | 10 ms / 82 to 93 ms | 23 to 26 ms |

Running the model inside `async def` blocks the server's event loop while it computes, because
`predict` is plain CPU work and not waiting. That is why `/health` slows from 0.34 ms when idle to about
19 ms under load. Plain `def` moves the work to threads and `/health` improves to about 12 ms, but the
throughput is 23% lower. It was tried and **not kept**. Two workers raised throughput to 719 to 930 a
second and four workers to 626 to 649, with longer slow tails (p95 up to 93 ms). The load comes from
one Python process on the same Mac, so it may be the limit, not the server. This does not show how many
workers are best.

## Known Limitations

- **Small and old.** 392 cars from 1970 to 1982. The model says nothing about a car built today, and
  the limits refuse anything outside that range.
- **One model, one split.** 118 held-out cars. The error of 2.06 mpg and the R squared of 0.854 would
  move with another seed. No tuning was done.
- **Timings come from one Mac.** Other machines will differ. Each is one run unless it says three, and
  a single request varies by a millisecond or two.
- **The load test is crude.** The client runs on the same computer as the server. The worker results
  are noisy and do not say how many workers to use.
- **Logging with several workers was not tested.** The log file rolls over, and rolling over while
  several server processes write to the same file was not tried.
- **The model is read at start-up only.** To use a retrained model, restart the server.
- **Origin is case-sensitive.** `USA` is refused.
- **No login, no HTTPS and no rate limit.** Anyone who can reach the port can use it, and `/predict`
  writes the values it receives to the log.
- **Only run on macOS with Python 3.12.**
- **Other lab folders not used.** `API_Labs/Streamlit_Labs` and `API_Labs/FLASK_GCP_LAB` are not part
  of this repo.
- **No automated tests and no CI.** `scripts/measure.py` and a run from a fresh clone are the checks.

## Lessons Learned

- **Checking input is part of what a model promises.** The forest answered for 50 cylinders and a
  weight of -5 as calmly as for a real car. The 422 is the only thing that tells a caller the answer
  would have been meaningless.
- **Do slow work once.** Reading the model on every request cost about 6 of the 7.6 ms. Loading it at
  start-up removed that, and the answers did not change.
- **`async def` does not make computing concurrent.** It helps when a handler waits. A model's
  `predict` does not wait, so it holds the event loop, and `/health` slows down under load. Plain `def`
  cured that and cost throughput.
- **An error message is output too.** An exception message can hold file paths or other details. The
  caller gets a fixed message and the log gets the traceback.
- **Overhead is per request, not per car.** One request of 100 cars took 2.8 to 2.9 ms. One request of 1
  car took 1.9 to 2.0 ms.
- **Measure before believing.** Plain `def` looked like the textbook fix and lowered throughput. More
  workers helped in one test and not in the next. The README says what each one did.

# Original lab README (kept for reference)

This is the lab's README as it was in the first commit. Its step 3 has the wrong command (see
[Fixed](#fixed)), and its screenshots show the original Iris API.


---
- Video Explanation: [FastAPI lab](https://www.youtube.com/watch?v=KReburHqRIQ&list=PLcS4TrUUc53LeKBIyXAaERFKBJ3dvc9GZ&index=4)
- Blog: [FastAPI Lab-1](https://www.mlwithramin.com/blog/fastapi-lab1)

---

## Overview

In this Lab, we will learn how to expose ML models as APIs using [FastAPI](https://fastapi.tiangolo.com/) and [uvicorn](https://www.uvicorn.org/).
1. **FastAPI**: FastAPI is a modern, fast (high-performance), web framework for building APIs with Python based on standard Python type hints.
2. **uvicorn**: Uvicorn is an [Asynchronous Server Gateway Interface - ASGI](https://youtu.be/vKjCkeJGbNk) web server implementation for Python. It is often used to serve FastAPI aplications.

The workflow involves the following steps:
1. Training a Decision Tree Classifier on Iris Dataset.
2. Serving the trained model as an API using FastAPI and uvicorn.

## Setting up the lab

1. Create a virtual environment(e.g. **fastapi_lab1_env**).
2. Activate the environment and install the required packages using `pip install -r requirements.txt`.

### Project structure

```
mlops_labs
└── fastapi_lab1
    ├── assets/
    ├── fastapi_lab1_env/
    ├── model/
    │   └── iris_model.pkl
    ├── src/
    │   ├── __init__.py
    │   ├── data.py
    │   ├── main.py
    │   ├── predict.py
    │   └── train.py
    ├── README.md
    └── requirements.txt
```

Note:
- **fastapi[all]** in **requirements.txt** will install optional additional dependencies for fastapi which contains **uvicorn** too.

## Running the Lab

1. First step is to train a Decision Tree Classifier(Although you have **`model/iris_model.pkl`** when you cloned from the repo, let's create a new model). To do this, move into **src/** folder with
    ```bash
    cd src
    ```
2. To train the Decision Tree Classifier, run:
    ```bash
    python train.py
    ```
3. To serve the trained model as an API, run:
    ```bash
    uvicorn app:main --reload
    ```
4. Testing endpoints - to view the documentation of your api model you can use [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) (or) [http://localhost:8000/docs](http://localhost:8000/docs) after you run you run your FastAPI app.
    
![API page](assets/docs.png)
   
You can also test out the results of your endpoints by interacting with them. Click on the dropdown button of your endpoint -> Try it out -> Fill the Request body -> Click on Execute button.

![API response](assets/api_response.png)

- You can also use other tools like [Postman](https://www.postman.com/) for API testing.

### FastAPI Syntax

- The instance of FASTAPI class can be defined as:
    ```bash
    app = FastAPI()
     ```
- When you run a FastAPI application, you often pass this app instance to an ASGI server uvicorn. The server then uses the app instance to handle incoming web requests and send responses based on the routes and logic you’ve defined in your FastAPI application.
- To run a FastAPI application, run:
    ```
    uvicorn main:app --reload
    ```
- In this command, **main** is the name of the Python file containing your app instance (without the .py extension), and **app** is the name of the instance itself. The **--reload** flag tells uvicorn to restart the server whenever code changes are detected, which is useful during development and should not be used in production.
- All the functions which should be used as API should be prefixed by **@app.get("/followed_by_endpoint_name")** or **@app.post("/followed_by_endpoint_name")**. This particular syntax is used to define route handlers (which function should handle an incoming request based on the URL and HTTP method), which are the functions responsible for responding to client requests to a given endpoint.
    1. **Decorator (@)**: This symbol is used to define a decorator, which is a way to dynamically add functionality to functions or methods. In FastAPI, decorators are used to associate a function with a particular HTTP method and path.
    2. **App Instance (app)**: This represents an instance of the FastAPI class. It is the core of your application and maintains the list of defined routes, request handlers, and other configurations.
    3. **HTTP Method (get, post, etc.)**: The HTTP method specifies the type of HTTP request the route will respond to. For example, get is used for retrieving data, and post is used for sending data to the server. FastAPI provides a decorator for each standard HTTP method, such as @app.put, @app.delete, @app.patch, and @app.options, allowing you to define handlers for different types of client requests. For detailed info refer to this webiste by [Mdn](https://developer.mozilla.org/en-US/docs/Web/HTTP/Methods).
    4. **Path/Endpoint ("/endpoint_name")**: This is the URL path where the API will be accessible. When a client makes a request to this path using the specified HTTP method, FastAPI will execute the associated function and return the response.
- Using **async** in FastAPI allows for non-blocking operations, enabling the server to handle other requests while waiting for I/O tasks, like database queries or model loading, to complete. This leads to improved concurrency and resource utilization, enhancing the application's ability to manage multiple simultaneous requests efficiently.

### Data Models in FastAPI

##### 1. IrisData class

```python
class IrisData(BaseModel):
    petal_length: float
    sepal_length:float
    petal_width:float
    sepal_width:float
```

The **IrisData** class is a [Pydantic model](https://docs.pydantic.dev/latest/concepts/models/) which defines the expected structure of the data for a request body. When you use it as a type annotation for a route operation parameter, FastAPI will perform the following actions:
- **Request Body Reading:** FastAPI will read the request body as JSON.
- **Data Conversion:** It will convert the corresponding types, if necessary.
- **Data Validation:** It will validate the data. If the data is invalid, it will return a 422 Unprocessable Entity error response with details about what was incorrect.

#### 2. IrisResponse class

```python
class IrisResponse(BaseModel):
    response:int
```

The **IrisResponse** class is another Pydantic model that defines the structure of the response data for an endpoint. When you specify **response_model=IrisResponse** in a route operation, it tells FastAPI to:
- **Serialize the Output**: Convert the output data to JSON format according to the IrisResponse model.
- **Document the API**: Include the IrisResponse model in the generated API documentation, so API consumers know what to expect in the response.

---

### FastAPI features

1. **Request Body Reading**: When a client sends a request to a FastAPI endpoint, the request can include a body with data. For routes that expect data (commonly POST, PUT, or PATCH requests), this data is often in JSON format. FastAPI automatically reads the request body by checking the Content-Type header, which should be set to application/json for JSON payloads.
2. **Data Conversion**: Once the request body is read, FastAPI utilizes Pydantic models to parse the JSON data. Pydantic attempts to construct an instance of the specified model using the data from the request body. During this instantiation, Pydantic converts the JSON data into the proper Python data types as declared in the model.
    - For instance, if the JSON object has a field like petal_length with a value of "5.1" (a string), and the model expects a float, Pydantic will transform the string into a float. If conversion isn't possible (say, the value was "five point one"), Pydantic will raise a validation error.
3. **Data Validation**: Pydantic checks that all required fields are present and that the values are of the correct type, adhering to any constraints defined in the model (such as string length or number range). If the validation passes, the endpoint has a verified Python object to work with. If validation fails (due to missing fields, incorrect types, or constraint violations), FastAPI responds with a 422 Unprocessable Entity status. This response includes a JSON body detailing the validation errors, aiding clients in correcting their request data.
4. **Error Handling**: Error handling in FastAPI can be effectively managed using the HTTPException class. HTTPException is used to explicitly signal an HTTP error status code and return additional details about the error. When an HTTPException is raised within a route, FastAPI will catch the exception and use its content to form the HTTP response.
- **Instantiation**: The HTTPException class is instantiated with at least two arguments: status_code and detail. The status_code argument is an integer that represents the HTTP status code (e.g., 404 for Not Found, 400 for Bad Request). The detail argument is a string or any JSON-encodable object that describes the error.
- **Response**: When an HTTPException is raised, FastAPI sends an HTTP response with the status code specified. The detail provided in the HTTPException is sent as the body of the response in JSON format.

```python
from fastapi import FastAPI, HTTPException

app = FastAPI()

@app.get("/items/{item_id}")
async def read_item(item_id: int):
    item = get_item_by_id(item_id)  # Hypothetical function to fetch an item
    if item is None:
        raise HTTPException(status_code=404, detail=f"Item with ID {item_id} not found")
    return item
```

In this example, **get_item_by_id** is a function that retrieves an item based on its ID. If no item with the given ID is found, an HTTPException with a 404 Not Found status code is raised, and the detail message is customized to include the ID of the item that was not found.

FastAPI will catch this exception and return a response with a 404 status code and a JSON body like this:

```json
{
    "detail": "Item with ID 1 not found"
}
```
- For more information on how to handle errors in FASTAPI refer to this [documentation](https://fastapi.tiangolo.com/tutorial/handling-errors/).
