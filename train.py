from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score
import joblib

df=pd.read_csv('crop_yield.csv')

# load and balance
balanced_df = (
    df.groupby("Region", group_keys=False)
      .apply(lambda x: x.sample(n=12500, random_state=42))
      .reset_index(drop=True)
)

print(balanced_df["Region"].value_counts())


# select features + targets
features=['Crop','Soil_Type','Fertilizer_Used','Irrigation_Used','Rainfall_mm','Temperature_Celsius','Weather_Condition']
target="Yield_tons_per_hectare"
model_df=balanced_df[features+[target]].copy()
model_df.dropna(subset=[target],inplace=True)

# encode the categorical features....giving the text numbers
encoders={}
for col in['Crop','Soil_Type', 'Weather_Condition']:
    le=LabelEncoder()
    model_df[col]=le.fit_transform(model_df[col].astype(str))
    encoders[col]=le

for col in ['Fertilizer_Used','Irrigation_Used']:
    if model_df[col].dtype==object:
        model_df[col]=model_df[col].map({'True':1,'False':0})


#split features and target
X=model_df[features]
y=model_df[target]
print(X.head())
print(y.describe())    

# train test split model
# train,test,validation sets
X_train,X_temp,y_train,y_temp=train_test_split(X,y,test_size=0.3,random_state=42)
X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=0.5,random_state=42)

# train the model
model=RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=-1)
model.fit(X_train,y_train)

# evaluate the validation set
val_preds=model.predict(X_val)
print(f"MAE: {mean_absolute_error(y_val,val_preds):.2f}")
print(f"R²: {r2_score(y_val,val_preds):.2f}")

# evaluation on test set
test_preds=model.predict(X_test)
print(f"Test MAE: {mean_absolute_error(y_test,test_preds):.2f}")
print(f"Test R²: {r2_score(y_test,test_preds):.2f}")

# save the model
joblib.dump(model,"yield_model.pkl")
joblib.dump(encoders,"encoders.pkl")
