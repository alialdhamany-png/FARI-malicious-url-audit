import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
d=pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv')
num=d.select_dtypes(include=[np.number])
print(num.shape, list(num.columns)[-3:])
_,s=train_test_split(num,test_size=40000,stratify=num['label'],random_state=42)
s.to_csv('phiusiil_40k.csv',index=False); print(s.shape, s.label.value_counts().to_dict())
