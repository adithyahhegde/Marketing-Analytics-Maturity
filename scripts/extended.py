import sys,zipfile,itertools,math
from pathlib import Path
import pandas as pd,numpy as np, statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,adjusted_rand_score
from sklearn.model_selection import KFold,cross_val_score
from sklearn.linear_model import LinearRegression
out=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as z:d=pd.read_csv(z.open(z.namelist()[0]))
groups={'DA':[f'DA{i}' for i in range(1,4)],'MP':[f'MP{i}' for i in range(1,5)],'MS':[f'MS{i}' for i in range(1,4)],'MA':[f'MA{i}' for i in range(1,14)],'MDM':[f'MSC{i}' for i in range(1,6)],'CP':[f'CP{i}' for i in range(1,4)]}
s=pd.DataFrame({k:d[v].where(d[v].ge(1)&d[v].le(7)).mean(axis=1,skipna=False) for k,v in groups.items()})
s=s[['DA','MP','MS','MA','MDM']].dropna(); predictors=['DA','MP','MS','MA']; n=len(s)
for c in predictors:s[c+'c']=s[c]-s[c].mean()
rows=[]
for f in ['MDM ~ MA','MDM ~ DA + MP + MS','MDM ~ DA + MP + MS + MA','MDM ~ DAc + MPc + MSc + MAc + MAc:MSc','MDM ~ DAc + MPc + MSc + MAc + MAc:DAc']:
 m=smf.ols(f,s).fit(cov_type='HC3');print(f,n,m.rsquared,m.rsquared_adj);print(pd.DataFrame({'b':m.params,'p':m.pvalues}).round(5));
 for t in m.params.index:rows.append([f,t,n,m.rsquared,m.rsquared_adj,m.params[t],m.pvalues[t],*m.conf_int().loc[t]])
pd.DataFrame(rows,columns='model term n r2 adjusted_r2 b p lower upper'.split()).to_csv(out/'extended_models.csv',index=False)
# exact Shapley decomposition of in-sample R2 across all subsets
r={():0.};
for k in range(1,5):
 for a in itertools.combinations(predictors,k):r[a]=smf.ols('MDM ~ '+' + '.join(a),s).fit().rsquared
vals={p:0. for p in predictors}
for perm in itertools.permutations(predictors):
 a=();
 for p in perm:
  b=tuple(x for x in predictors if x in (*a,p));vals[p]+=(r[b]-r[a])/24;a=b
pd.Series(vals,name='R2_contribution').to_csv(out/'relative_importance.csv');print('Shapley',vals)
# repeated held out prediction on identical complete sample
cv=KFold(10,shuffle=True,random_state=42)
for a in [['MA'],['DA','MP','MS'],predictors]:print('CV',a,cross_val_score(LinearRegression(),s[a],s.MDM,cv=cv,scoring='neg_mean_squared_error').mean())
X=StandardScaler().fit_transform(s[predictors]); scores=[]
for k in range(2,7):
 m=KMeans(n_clusters=k,n_init=30,random_state=42).fit(X);score=silhouette_score(X,m.labels_);scores.append([k,score]);print('cluster',k,score)
pd.DataFrame(scores,columns=['k','silhouette']).to_csv(out/'cluster_diagnostics.csv',index=False)
k=max(scores,key=lambda x:x[1])[0];m=KMeans(n_clusters=k,n_init=30,random_state=42).fit(X);s['cluster']=m.labels_;profile=s.groupby('cluster')[predictors+['MDM']].mean();profile['n']=s.groupby('cluster').size();profile.to_csv(out/'cluster_profiles.csv');print(profile)
