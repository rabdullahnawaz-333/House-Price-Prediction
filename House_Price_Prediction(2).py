"""Synthetic Pakistani property regression experiment; prices in million PKR."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
FEATURES = ['City','Type','Area_sqft','Bedrooms','Bathrooms','Age_years','Distance_km']
TARGET = 'Price_mPKR'

def generate_properties(n=1200):
    rng = np.random.default_rng(42)
    city = rng.choice(['Islamabad','Rawalpindi','Lahore','Karachi'], n)
    kind = rng.choice(['House','Apartment','Plot'], n)
    area = rng.integers(500, 5001, n)
    beds = np.where(kind == 'Plot', 0, np.clip(area//700 + rng.integers(-1,2,n),1,7))
    baths = np.where(kind == 'Plot', 0, np.maximum(1,beds+rng.integers(-1,2,n)))
    age = np.where(kind == 'Plot', 0, rng.integers(0,31,n))
    distance = rng.uniform(1,30,n).round(1)
    city_rate = pd.Series(city).map({'Islamabad':1.35,'Rawalpindi':0.85,'Lahore':1.05,'Karachi':1.15}).to_numpy()
    type_rate = pd.Series(kind).map({'House':1.2,'Apartment':0.85,'Plot':0.65}).to_numpy()
    price = (0.035*area + 0.000003*area**2)*city_rate*type_rate + 2*beds + 1.5*baths - 0.35*age - 0.6*distance + rng.normal(0,5,n)
    return pd.DataFrame(dict(zip(FEATURES,[city,kind,area,beds,baths,age,distance]))).assign(Price_mPKR=np.maximum(5,price).round(3))

def experiment(df, charts=True):
    print('DATASET PREVIEW\n',df.head().to_string(index=False))
    print('Shape:',df.shape,'\nMissing values:\n',df.isna().sum())
    X = df[FEATURES]; y = df[TARGET]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42)
    print('Training records:',len(X_train),'Testing records:',len(X_test))
    prep = ColumnTransformer([('numeric',SimpleImputer(strategy='median'),FEATURES[2:]),('category',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),FEATURES[:2])])
    estimators = {'Linear Regression':LinearRegression(),'Decision Tree':DecisionTreeRegressor(max_depth=10,random_state=42),'Random Forest':RandomForestRegressor(n_estimators=100,max_depth=15,random_state=42,n_jobs=-1),'KNN':KNeighborsRegressor(n_neighbors=5)}
    models={}; rows=[]
    def metrics(actual,pred):
        return [mean_absolute_error(actual,pred),np.sqrt(mean_squared_error(actual,pred)),r2_score(actual,pred)]
    for name,estimator in estimators.items():
        steps=[('prepare',clone(prep))]
        if name=='KNN': steps.append(('scale',StandardScaler(with_mean=False)))
        model=Pipeline(steps+[('regressor',estimator)])
        cv=-cross_val_score(model,X_train,y_train,cv=KFold(5,shuffle=True,random_state=42),scoring='neg_root_mean_squared_error').mean()
        start=perf_counter(); model.fit(X_train,y_train); elapsed=perf_counter()-start
        print(f'{name} trained successfully ({elapsed:.4f} seconds)')
        models[name]=model
        rows.append([name,cv,*metrics(y_train,model.predict(X_train)),*metrics(y_test,model.predict(X_test)),elapsed])
    results=pd.DataFrame(rows,columns=['Model','CV RMSE','Train MAE','Train RMSE','Train R2','Test MAE','Test RMSE','Test R2','Fit seconds']).set_index('Model')
    winner=results['CV RMSE'].idxmin(); model=models[winner]
    print('\nMODEL COMPARISON (million PKR)\n',results.round(3).to_string()); print('Selected by training cross-validation:',winner)
    properties=pd.DataFrame([['Islamabad','House',2500,4,4,5,8],['Lahore','Apartment',1200,2,2,8,12],['Karachi','House',3000,5,4,12,15]],columns=FEATURES)
    properties['Predicted_mPKR']=model.predict(properties).round(2)
    print('\nNEW PROPERTY ESTIMATES\n',properties.to_string(index=False))
    ordered=y_test.sort_values(); cases=ordered.iloc[[0,len(ordered)//2,-1]]
    held=X_test.loc[cases.index,FEATURES[:3]].copy(); held['Actual']=cases; held['Predicted']=model.predict(X_test.loc[cases.index]); held['Absolute error']=(held.Actual-held.Predicted).abs()
    print('\nHELD-OUT PROPERTY TESTS\n',held.round(3).to_string(index=False))
    if charts:
        results[['Train RMSE','Test RMSE']].plot.bar(rot=15); plt.ylabel('RMSE (million PKR)'); plt.tight_layout(); plt.show()
        plt.figure(); plt.scatter(y_test,model.predict(X_test),alpha=.6); lo,hi=y_test.min(),y_test.max(); plt.plot([lo,hi],[lo,hi],'--'); plt.xlabel('Actual synthetic price'); plt.ylabel('Predicted price'); plt.title(winner); plt.tight_layout(); plt.show()
    return results

if __name__=='__main__':
    path=ROOT/'house_property_dataset.csv'
    if not path.exists(): generate_properties().to_csv(path,index=False)
    experiment(pd.read_csv(path))
