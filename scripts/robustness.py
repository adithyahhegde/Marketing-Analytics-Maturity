import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.linear_model import LinearRegression
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1]) as z: d=pd.read_csv(z.open(next(x for x in z.namelist() if x.endswith('.csv'))))
groups={'DA':[f'DA{i}' for i in range(1,4)],'MP':[f'MP{i}' for i in range(1,5)],'MS':[f'MS{i}' for i in range(1,4)],'MA':[f'MA{i}' for i in range(1,14)],'MDM':[f'MSC{i}' for i in range(1,6)]}
s=pd.DataFrame({k:d[v].where(d[v].ge(1)&d[v].le(7)).mean(axis=1,skipna=False) for k,v in groups.items()}).dropna()
ps=['MA','DA','MP','MS']; cols=[x+'c' for x in ps]
for c in ps:s[c+'c']=s[c]-s[c].mean()
s['MAxMS']=s.MAc*s.MSc;s['MAxDA']=s.MAc*s.DAc
forms={'basic':'MDM ~ MAc','additive':'MDM ~ MAc + DAc + MPc + MSc','support':'MDM ~ MAc + DAc + MPc + MSc + MAxMS','data':'MDM ~ MAc + DAc + MPc + MSc + MAxDA','joint':'MDM ~ MAc + DAc + MPc + MSc + MAxMS + MAxDA'}
rows=[]; scores=[]; cv=RepeatedKFold(n_splits=10,n_repeats=10,random_state=42)
for name,f in forms.items():
 m=smf.ols(f,s).fit(cov_type='HC3'); X=m.model.exog[:,1:]; mse=-cross_val_score(LinearRegression(),X,s.MDM,cv=cv,scoring='neg_mean_squared_error'); scores.append([name,m.nobs,m.rsquared,m.rsquared_adj,mse.mean(),mse.std(ddof=1),m.aic]);
 for term in m.params.index:rows.append([name,term,m.params[term],m.bse[term],m.pvalues[term],*m.conf_int().loc[term]])
models=pd.DataFrame(rows,columns=['model','term','b','se','p','lo','hi']);models.to_csv(out/'robustness_models.csv',index=False); cvdf=pd.DataFrame(scores,columns=['model','n','r2','adjusted_r2','cv_mse','fold_mse_sd','aic']);cvdf.to_csv(out/'robustness_cv.csv',index=False)
j=smf.ols(forms['joint'],s).fit(cov_type='HC3');print('joint',j.wald_test('MAxMS=0, MAxDA=0',scalar=True)); print(models[models.term.isin(['MAxMS','MAxDA'])].to_string(index=False));print(cvdf.to_string(index=False))
# Simple slopes at observed quartiles, HC3 delta-method confidence intervals.
sl=[]
for name,mod,term in [('support','MSc','MAxMS'),('data','DAc','MAxDA')]:
 m=smf.ols(forms[name],s).fit(cov_type='HC3')
 for quant in [.25,.5,.75]:
  z=s[mod].quantile(quant);v=np.zeros(len(m.params));v[list(m.params.index).index('MAc')]=1;v[list(m.params.index).index(term)]=z
  t=m.t_test(v);sl.append([name,quant,z+s[mod[:-1]].mean(),float(t.effect[0]),float(t.pvalue),*t.conf_int()[0]])
pd.DataFrame(sl,columns=['model','quantile','moderator_score','slope','p','lo','hi']).to_csv(out/'simple_slopes.csv',index=False)
# Pair of separate interactions: Holm adjustment (exploratory testing family).
a=models[(models.model=='support')&(models.term=='MAxMS') | (models.model=='data')&(models.term=='MAxDA')].copy();a['holm_p']=multipletests(a.p,method='holm')[1];a.to_csv(out/'interaction_adjustment.csv',index=False)
# Bootstrap cluster stability: fit scaler and k-means on resamples, predict all original rows, compare to reference.
X=s[ps].to_numpy();scale=StandardScaler().fit(X);ref=KMeans(n_clusters=2,n_init=30,random_state=42).fit_predict(scale.transform(X)); rng=np.random.default_rng(42);aris=[]
for i in range(200):
 idx=rng.integers(0,len(X),len(X));sc=StandardScaler().fit(X[idx]);km=KMeans(n_clusters=2,n_init=10,random_state=i).fit(sc.transform(X[idx]));aris.append(adjusted_rand_score(ref,km.predict(sc.transform(X))))
pd.DataFrame({'adjusted_rand_index':aris}).to_csv(out/'cluster_stability.csv',index=False);print('ARI',np.quantile(aris,[.05,.5,.95]),np.mean(aris))
# Plot derived results, not raw respondents.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
fig,ax=plt.subplots(figsize=(6.6,3.2));ax.bar(cvdf.model,cvdf.cv_mse,color='#47779a');ax.set_ylabel('Mean held-out squared error');ax.set_ylim(0,max(cvdf.cv_mse)*1.20);[ax.text(i,v+.025,f'{v:.3f}',ha='center') for i,v in enumerate(cvdf.cv_mse)];fig.tight_layout();fig.savefig(out/'cv_comparison.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.6,3.2));labels=['Managerial support','Data availability'];ss=pd.read_csv(out/'simple_slopes.csv');
for i,name in enumerate(['support','data']):
 x=ss[ss.model==name];ax.errorbar(np.arange(3)+(-.05 if i==0 else .05),x.slope,yerr=[x.slope-x.lo,x.hi-x.slope],marker='o',capsize=4,label=labels[i]);
ax.set_xticks(range(3),['25th percentile','Median','75th percentile']);ax.set_ylabel('Analytics usage slope');ax.axhline(0,color='grey',lw=.7);ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'moderation_slopes.png',dpi=220);plt.close(fig)
print(pd.read_csv(out/'simple_slopes.csv').to_string(index=False));print(a.to_string(index=False))
# Check whether omitted curvature can explain apparent interactions.
for c in ['MAc','DAc','MSc','MPc']:s[c+'2']=s[c]**2
quadbase=forms['additive']+' + MAc2 + DAc2 + MSc2 + MPc2'; qrows=[]
for name,f in [('quadratic_additive',quadbase),('quadratic_joint',quadbase+' + MAxMS + MAxDA')]:
 m=smf.ols(f,s).fit(cov_type='HC3'); mse=-cross_val_score(LinearRegression(),m.model.exog[:,1:],s.MDM,cv=cv,scoring='neg_mean_squared_error');p=float(m.wald_test('MAxMS=0, MAxDA=0',scalar=True).pvalue) if name=='quadratic_joint' else np.nan;qrows.append([name,m.rsquared,m.rsquared_adj,mse.mean(),p]);
pd.DataFrame(qrows,columns=['model','r2','adjusted_r2','cv_mse','joint_interaction_p']).to_csv(out/'curvature_sensitivity.csv',index=False);print(pd.read_csv(out/'curvature_sensitivity.csv').to_string(index=False))
