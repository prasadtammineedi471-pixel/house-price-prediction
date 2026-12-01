# Bengaluru House Price Predictor

An end-to-end machine learning project that predicts house prices in Bengaluru
and serves predictions through a FastAPI REST API.

## Dataset
Bengaluru House Price Data (Kaggle), 13,320 listings with location, area,
BHK, bathrooms and price (in lakhs).

## Data Cleaning
- Dropped columns with many missing values or weak signal (society, balcony, availability, area_type)
- Converted `size` ("2 BHK") to a numeric `bhk` feature
- Converted `total_sqft` to numbers (averaged ranges like "2100 - 2850", dropped unit-based values)
- Grouped locations with 10 or fewer listings into "other"
- Removed outliers:
  - Area per BHK below 300 sqft
  - Price per sqft outside one standard deviation of each location's mean
  - 3 BHK homes priced lower per sqft than the average 2 BHK in the same location
  - Bathrooms equal to or above BHK + 2
- Final dataset: 13,320 rows reduced to 7286. This was a deliberate trade-off: less data, but more consistent.

## Models (5-split cross-validation, R²)
| Model | CV R² |
| **Linear Regression** | **0.840** |
| Random Forest (default and tuned) | 0.822 |
| Gradient Boosting | 0.798 |
| Decision Tree | 0.767 |

Linear Regression won, likely because the dataset is small, heavily cleaned and
roughly linear in area. Final model: Linear Regression with MAE of about ₹17.7 lakh.

## Tech Stack
Python, pandas, scikit-learn, FastAPI, Uvicorn, Pydantic, joblib

## Run Locally
git clone https://github.com/prasadtammineedi471-pixel/house-price-prediction.git
cd house-price-predictor
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
Open http://127.0.0.1:8000/docs to try the API.

## Example
POST /predict
json
{"location": "Whitefield", "total_sqft": 1200, "bath": 2, "bhk": 2}

Response:
json
{"predicted_price_lakhs": 69.68}


## Screenshots
<img width="901" height="718" alt="image" src="https://github.com/user-attachments/assets/95c3a28d-4a43-4cbf-90da-3b8d5f58ab92" />

