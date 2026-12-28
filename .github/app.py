import pickle
import numpy as np
from fastapi import FastApi
from pydantic import BaseModel,Field
app = FastAPI(title="Iris Prediction API")
# Load trained model
with open("iris_model.pkl","rb")as file:'
  model = pickle.load(file)
# Input validation
class IrisInput(BaseMODEL):
  sepal_length: float = Field(gt=0)
  sepal_width: float = Field(gt=0)
  sepal_length: float = Field(gt=0)
petal_width: float = Field(gt=0)
flower_names = ["Setosa","Versicolor","virginica"]
# Prediction endpoint
@app.post("/predict(data: IrisInput):
          input_data = np.array([[
          data.sepal_length,
          data.sepal_width,
          data.petal_length,
          data.petal_width
          ]])
          prediction = model.predict(input_daat)[0]
          probabilities = model.predict_proba(input_data)[0]
          return {
          "prediction":flower_names[int(prediction)],
          "class_number":int(prediction),
          "confidence":round(float(max(probabilities)),4)
          }
          @app.get("/")
          def home():
          return {"message":"Iris API is running"}
          
          
