\
\
import os,re,sys,sqlite3,unicodedata as u,pandas as pd,numpy as np
H=os.environ["COMMON_DIR"];O=os.environ["PROJECT_ROOT"];N=lambda s:re.sub(r'\s','',u.normalize('NFC',str(s)))
OUT=sys.argv[1] if len(sys.argv)>1 else f'{O}/패널/TRANS_결과_E_v1.csv'
K=pd.read_csv(f'{H}/02_경계/DB_229코드.csv',dtype=str)
D=pd.read_csv(f'{O}/자료/raw_DT_1B34E13_운수사고.csv',dtype=str,encoding='utf-8-sig')
D=D[(D.ITM_ID=='T1')&D.PRD_DE.between('2011','2024')].rename(columns={'C2':'code','C3_NM':'sex'})
D['year']=D.PRD_DE.astype(int);D['dash']=D.DT.eq('-');D['v']=pd.to_numeric(D.DT.replace('-','0'),errors='raise')
X=pd.read_csv(f'{O}/코드표/TRANS_KOSIS_C2_229대응.csv',dtype=str)
nat=D[D.code=='00'].pivot_table(index='year',columns='sex',values='v',aggfunc='sum')
M=D.merge(X[X.role!='제외'][['kosis_code','sigungu_cd','role']],left_on='code',right_on='kosis_code',how='inner')
un=set(D.code)-set(X.kosis_code)-{c for c in D.code if len(c)==2}
assert X[X.role=='제외'].kosis_code.map(lambda c:D[D.code==c].v.sum()).eq(0).all()
x=M.rename(columns={'sigungu_cd':'t'})[['t','year','sex','role','v','dash','code']]
city=x[x.role=='시군구'];full=set(zip(city.t,city.year))
use=x[(x.role=='시군구')|~pd.Series(list(zip(x.t,x.year)),index=x.index).isin(full)]
S=use.groupby(['t','year','sex']).v.sum().unstack('sex');dash=use.groupby(['t','year']).dash.sum()
print('연결 안 된 지역',sorted(un));print('칸 수',len(S),'| 지역',S.index.get_level_values(0).nunique())
tot=S.groupby('year').sum();print('전국 대비 차이(계·남·여):',(tot-nat[tot.columns]).abs().max().to_dict())
print('계=남+여 위반',int(((S['계']-S['남자']-S['여자']).abs()>0).sum()),'| "-" 칸(성 포함 행 수)',int(dash.sum()),'| 계 0인 칸',int((S['계']==0).sum()))
gu=x[x.role=='일반구'].groupby(['t','year','sex']).v.sum().unstack('sex');ci=city.groupby(['t','year','sex']).v.sum().unstack('sex').reindex(gu.index)
dd=(gu['계']-ci['계']).dropna();print('일반구 합-시 행: 비교',len(dd),'다름',int((dd!=0).sum()),dd[dd!=0].head(8).to_dict())
POP=pd.read_csv(f'{H}/04_패널/성연령인구_229x14_v1.csv',dtype={'t':str});B18=[c for c in POP.columns if c not in('t','year','sex')]
assert POP[B18].notna().all().all() and len(POP)==3206*2
L=pd.read_csv(os.environ["SOURCE_DIR"].rstrip("/") + "/DT_1B34E01_national_long.csv",encoding='utf-8-sig')
L=L[L.cause.str.contains('운수사고')&(L['item']=='사망자수')&L.year.between(2011,2024)];print('전국 사인 이름',L.cause.unique())
def b18(a):
    a=N(a)
    if a in('0세','1-4세'):return '0-4'
    if a in('85-89세','90세이상'):return '85+'
    m=re.fullmatch(r'(\d+)-(\d+)세',a);return f'{m[1]}-{m[2]}' if m and int(m[2])-int(m[1])==4 and int(m[1])<=80 else None
L['band']=L.age.map(b18);NB=L[L.band.notna()&L.sex.isin(['남자','여자'])].groupby(['year','sex','band']).value.sum().unstack()[B18]
unk=L[(L.age=='연령미상')&L.sex.isin(['남자','여자'])].groupby(['year','sex']).value.sum();T=L[(L.age=='계')&L.sex.isin(['남자','여자'])].set_index(['year','sex']).value
print('전국 연령합+미상-계 최대차',float((NB.sum(1)+unk.reindex(NB.index).fillna(0)-T.reindex(NB.index)).abs().max()),'| 연령미상 합',int(unk.sum()))
print('전국(DT_1B34E01 계) vs DT_1B34E13 전국 계 차이',(L[(L.age=='계')&(L.sex=='계')].set_index('year').value-nat['계']).abs().max())
P=POP.set_index(['t','year','sex'])[B18];NP=P.groupby(['year','sex']).sum();R=NB/NP;E=0;Ea=0
Pa=P.groupby(['t','year']).sum();Ra=NB.groupby('year').sum()/NP.groupby('year').sum()
for z in('남자','여자'):
    q=P.xs(z,level='sex');E=E+pd.Series((q.to_numpy()*R.xs(z,level='sex').loc[q.index.get_level_values('year')].to_numpy()).sum(1),index=q.index)
Ea=pd.Series((Pa.to_numpy()*Ra.loc[Pa.index.get_level_values('year')].to_numpy()).sum(1),index=Pa.index)
C=S['계'].rename('cases');resc=lambda e:e*C.groupby(level='year').transform('sum').reindex(e.index)/e.groupby(level='year').transform('sum')
out=pd.DataFrame({'cases':C,'E_sexage':resc(E),'E_age':resc(Ea),'E_raw_sexage':E,'cases_m':S['남자'],'cases_f':S['여자']})
pop=pd.read_csv(f'{H}/04_패널/인구_칸별_v3.csv',dtype={'sigungu_cd':str}).set_index(['sigungu_cd','year']);out=out.join(pop[['population']].rename_axis(['t','year']))
out['pop_ratio']=Pa.sum(1).reindex(out.index)/out.population;print('성×연령 인구 합/총인구',out.pop_ratio.min(),out.pop_ratio.max())
print('재척도 전 E 합/사망 합(연도별)',(E.groupby(level='year').sum()/C.groupby('year').sum()).round(4).to_dict())
out.rename_axis(['sigungu_cd','year']).reset_index().to_csv(OUT,index=False,encoding='utf-8-sig')
db=sqlite3.connect('file:'+os.environ['REFERENCE_DB']+'?mode=ro',uri=True)
b=pd.read_sql("select fbd_region,year,cases,E from disease_panel where tag='TRANS'",db);b['t']=b.fbd_region.map(N).map({N(a):c for a,c in zip(K.fbd_region,K.sigungu_cd)})
z=out.join(b.set_index(['t','year'])[['cases','E']].rename(columns={'cases':'db_cases','E':'db_E'}))
print('DB 대조: 칸',int(z.db_cases.notna().sum()),'cases 다름',int((z.cases!=z.db_cases).sum()),'| E_sexage/DB E 범위',(z.E_sexage/z.db_E).min(),(z.E_sexage/z.db_E).max(),'| E_age/DB E',(z.E_age/z.db_E).min(),(z.E_age/z.db_E).max())
print(z[z.cases!=z.db_cases].head(10))
for c in['29010','33040','38110','39010','39020','31050']:
    print(c,K.set_index('sigungu_cd').key.get(c),out.loc[c].cases.tolist() if c in out.index.get_level_values(0) else '없음')
print('연도별 사망',C.groupby('year').sum().astype(int).to_dict())
