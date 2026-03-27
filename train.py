from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
df=pd.read_csv('crop_yield.csv')

# load and balance
balanced_df = (
    df.groupby("Region", group_keys=False)
      .apply(lambda x: x.sample(n=12500, random_state=42))
      .reset_index(drop=True)
)

print(balanced_df["Region"].value_counts())


# select features + targets
features=['Crop','Soil_Type','Fertilizer_Used','Irrigation_Used']
target="Yield_tons_per_hectare"
model_df=balanced_df[features+[target]].copy()
model_df.dropna(subset=[target],inplace=True)

# encode the categorical features....giving the text numbers
for col in['Crop','Soil_Type']:
    le=LabelEncoder()
    model_df[col]=le.fit_transform(model_df[col].astype(str))

for col in ['Fertilizer_Used','Irrigation_Used']:
    if model_df[col].dtype==object:
        model_df[col]=model_df[col].map({'True':1,'False':0})


#split features and target
X=model_df[features]
y=model_df[target]
print(X.head())
print(y.describe())    

