"""Small standalone demonstration of house price regression using 40 synthetic records."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

root=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
path=root/'house_price_demo.csv'
if not path.exists():
    rng=np.random.default_rng(17)
    area=np.arange(600,4600,100)
    pd.DataFrame({'Area_sqft':area,'Price_mPKR':(0.035*area+0.000003*area**2+rng.normal(0,3,len(area))).round(3)}).to_csv(path,index=False)
df=pd.read_csv(path)
X=df[['Area_sqft']]; y=df['Price_mPKR']
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42)
models={'Linear Regression':LinearRegression(),'Decision Tree':DecisionTreeRegressor(max_depth=10,random_state=42),'Random Forest':RandomForestRegressor(n_estimators=100,max_depth=15,random_state=42),'KNN':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=5))}
print('DEMO DATA\n',df.head().to_string(index=False)); print('Training:',len(a),'Testing:',len(b))
for name,model in models.items():
    model.fit(a,c); p=model.predict(b)
    print(name, '| MAE:',round(mean_absolute_error(d,p),3),'| RMSE:',round(np.sqrt(mean_squared_error(d,p)),3),'| R2:',round(r2_score(d,p),3),'| 2500 sqft estimate:',round(model.predict(pd.DataFrame({'Area_sqft':[2500]}))[0],2),'million PKR')
