import pandas as pd,numpy as np,statsmodels.formula.api as smf,zipfile,sys
from scipy.stats import spearmanr,pearsonr
from pathlib import Path
out=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as z: d=pd.read_csv(z.open(z.namelist()[0]))
groups={'DA':[f'DA{i}' for i in range(1,4)],'MP':[f'MP{i}' for i in range(1,5)],'MS':[f'MS{i}' for i in range(1,4)],'MA':[f'MA{i}' for i in range(1,14)],'MDM':[f'MSC{i}' for i in range(1,6)],'CP':[f'CP{i}' for i in range(1,4)]}
items=sum(groups.values(),[]); d[items]=d[items].where(((d[items]>=1) & (d[items]<=7))); audit=pd.DataFrame({'mean':d[items].mean(),'sd':d[items].std(),'missing':d[items].isna().sum()});audit.to_csv(out/'item_audit.csv'); print(audit.round(3));
s=pd.DataFrame(index=d.index)
for k,v in groups.items(): s[k]=d[v].mean(axis=1,skipna=False)
for k,v in [('customer',['MA1','MA2','MA4','MA7']),('product',['MA9','MA10','MA8','MA11','MA12','MA5']),('general',['MA3','MA6','MA13'])]:s[k]=d[v].mean(axis=1,skipna=False)
s['MA_equal_domains']=s[['customer','product','general']].mean(axis=1,skipna=False)
s['maturity_proxy']=s[['DA','MP','MS','MA_equal_domains']].mean(axis=1,skipna=False)
for c in ['empno','industry','senir']:s[c]=d[c]
print(s.describe().round(3));s.describe().to_csv(out/'descriptive.csv');s.corr().to_csv(out/'correlations.csv'); print('correlations',s[['MA','MDM','maturity_proxy']].corr());
for k in ['MP','MS','MDM']:
 x=d[groups[k]].dropna(); n=x.shape[1]; print('alpha',k,n/(n-1)*(1-x.var().sum()/x.sum(axis=1).var()))
rows=[]
for formula in ['MDM ~ MA','MDM ~ MA + C(empno) + C(industry) + senir','MDM ~ MA_equal_domains','MDM ~ maturity_proxy','MDM ~ MA + DA + MP + MS','MA ~ DA + MP + MS + CP']:
 m=smf.ols(formula,s).fit(cov_type='HC3');print(formula,m.nobs,m.rsquared);print(m.params.round(3));print(m.pvalues.round(6));
 for term in m.params.index:rows.append(dict(model=formula,term=term,n=m.nobs,r2=m.rsquared,b=m.params[term],se=m.bse[term],p=m.pvalues[term],lo=m.conf_int().loc[term,0],hi=m.conf_int().loc[term,1]))
pd.DataFrame(rows).to_csv(out/'regression.csv',index=False)
x=s[['MA','MDM']].dropna();print('pearson',pearsonr(x.MA,x.MDM),'spearman',spearmanr(x.MA,x.MDM));
