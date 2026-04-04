# using XGBoost because it reduces prediction error and variance
import pickle
import numpy as np
import pandas as pd
import warnings 
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
from xgboost import XGBRegressor

# loading the dataset
df=pd.read_csv("smartcrop_maize_dataset.csv")
print(df.head())

df['Has_Disease']=df["Disease_Name"].notna().astype(int)

df['Has_Intercropping']=(df['Intercropping']=='Yes').astype(int)
df['Has_Pest_Observed']=(df['Pest_Observed']=='Yes').astype(int)

df['Has_Pesticide_Product']=df["Pesticide_Product"].notna().astype(int)
df['Has_Companion_Crop']=df["Companion_Crop"].notna().astype(int)

df.drop(columns=["Planting_Date","Harvest_Date","Pesticide"
"_Used","Intercropping","Pest_Observed","Disease_Observed","Disease_Onset_Week","Pest_Type","Planting_Density_per_ha"],inplace=True)

# County,Sub_County,Latitude,Longitude,Altitude_m,Soil_Type,Planting_Date,Harvest_Date,Growing_Season,Variety,Farm_Size_ha,Planting_Density_per_ha,Previous_Crop,Fertilizer_Type,Fertilizer_Amount_kg_ha,Fertilizer_Timing,Pesticide_Used,Pesticide_Product,Pesticide_Frequency,Irrigation_Method,Irrigation_Freq_per_week,Weeding_Method,Weeding_Frequency,Intercropping,Companion_Crop,Avg_Temp_C,Total_Rainfall_mm,Dry_Spells,Avg_Humidity_pct,Soil_Moisture_pct,Disease_Observed,Disease_Name,Disease_Onset_Week,Pest_Observed,Pest_Type,Yield_kg_ha


df.fillna({
    "Pesticide_Product": "None",
    "Companion_Crop": "None",
    "Disease_Name": "None",
    "Fertilizer_Timing": "None",
    "Fertilizer_Type": "None",
    "Disease_Severity": "None"
}, inplace=True
  
)
# encode categorical columns
cat_cols=df.select_dtypes(include=["object","string"]).columns.tolist()

label_encoders = {}
for col in cat_cols:
    print(f"  {col} ({df[col].nunique()} unique values)")
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le  

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

# split into features and target   
X = df.drop(columns=["Yield_kg_ha"])
y = df["Yield_kg_ha"]

print("\n" + "=" * 60)
print("FEATURES USED FOR TRAINING")
print("=" * 60)
for i, col in enumerate(X.columns, 1):
    print(f"  {i:>2}. {col}")
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,    # 80% train — 4,000 rows / 20% test — 1,000 rows
    random_state=42,  # fixed seed for reproducibility
)
 
print(f"\n  Train : {X_train.shape[0]} rows")
print(f"  Test  : {X_test.shape[0]} rows")

# train the XGBoost model
print("\n" + "=" * 60)
print("TRAINING XGBoost")
print("=" * 60)
 
model = XGBRegressor(
    n_estimators          = 500,
    learning_rate         = 0.05,
    max_depth             = 6,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    random_state          = 42,
    early_stopping_rounds = 50,
    eval_metric           = "rmse",
    verbosity             = 0,
)
 
model.fit(
    X_train, y_train,
    eval_set = [(X_test, y_test)],
    verbose  = False,
)

print(f"  Trees trained (best iteration): {model.best_iteration}")

# evaluate on test set
preds = model.predict(X_test)
 
mae  = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2   = r2_score(y_test, preds)
 
print("\n" + "=" * 60)
print("TEST SET PERFORMANCE")
print("=" * 60)
print(f"  MAE  : {mae:.2f} kg/ha   ← average prediction error")
print(f"  RMSE : {rmse:.2f} kg/ha   ← penalises large errors more")
print(f"  R²   : {r2:.4f}          ← {r2*100:.1f}% of yield variance explained")

# cross-validation 5 fold
print("\n" + "=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)
 
cv_model = XGBRegressor(
    n_estimators     = model.best_iteration,  # use the optimal iteration found above
    learning_rate    = 0.05,
    max_depth        = 6,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    random_state     = 42,
    verbosity        = 0,
)
 
cv_scores = cross_val_score(cv_model, X, y, cv=5, scoring="r2", n_jobs=-1)
 
print(f"  R² per fold : {[round(s, 4) for s in cv_scores]}")
print(f"  Mean R²     : {cv_scores.mean():.4f}")
print(f"  Std R²      : {cv_scores.std():.4f}  ← lower = more consistent")

# feature importance
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE (Top 15)")
print("=" * 60)
 
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)
 
for feat, score in importance.head(15).items():
    bar = "█" * int(score * 300)
    print(f"  {feat:<32} {score:.4f}  {bar}")


# save model
with open("xgboost_yield_model.pkl", "wb") as f:
    pickle.dump(model, f)
 
print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)
print("  xgboost_yield_model.pkl  — trained XGBoost model")
print("  label_encoders.pkl       — encoders for categorical columns")
print()
print("  To load and predict in your API:")
print()
print("    import pickle, pandas as pd")
print("    with open('xgboost_yield_model.pkl', 'rb') as f:")
print("        model = pickle.load(f)")
print("    with open('label_encoders.pkl', 'rb') as f:")
print("        encoders = pickle.load(f)")
print()
print("    # apply same feature engineering, then:")
print("    prediction = model.predict(farmer_df)[0]")
