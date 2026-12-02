\
\
import os,re,sqlite3,unicodedata as u,pandas as pd,numpy as np
H=os.environ["COMMON_DIR"];O=os.environ["PROJECT_ROOT"];N=lambda s:re.sub(r'\s','',u.normalize('NFC',str(s)))
K=pd.read_csv(f'{H}/02_경계/DB_229코드.csv',dtype=str);K['key']=K.key.map(N);cd=K.set_index('key').sigungu_cd.to_dict()
D=pd.read_csv(f'{O}/자료/raw_DT_1B34E13_운수사고.csv',dtype=str,encoding='utf-8-sig')
D=D[(D.ITM_ID=='T1')&D.PRD_DE.between('2011','2024')].rename(columns={'C2':'code','C2_NM':'nm','C3_NM':'sex'})
D['year']=D.PRD_DE.astype(int);D['dash']=D.DT.eq('-');D['v']=pd.to_numeric(D.DT.replace('-','0'),errors='raise');D['n']=D.nm.map(N)
SH={'서울특별시':'서울시','부산광역시':'부산시','대구광역시':'대구시','인천광역시':'인천시','광주광역시':'광주시','대전광역시':'대전시','울산광역시':'울산시','세종특별자치시':'세종시','강원도':'강원도','강원특별자치도':'강원도','전라북도':'전라북도','전북특별자치도':'전라북도','제주특별자치도':'제주도','제주도':'제주도','경기도':'경기도','충청북도':'충청북도','충청남도':'충청남도','전라남도':'전라남도','경상북도':'경상북도','경상남도':'경상남도'}
CITY=['고양시','성남시','수원시','안산시','안양시','용인시','부천시','청주시','천안시','전주시','포항시','창원시','화성시']
OLD={'경기도|여주군':'경기도|여주시','충청남도|당진군':'충청남도|당진시','인천시|남구':'인천시|미추홀구','경상북도|군위군':'대구시|군위군','충청북도|청원군':'충청북도|청주시','충청남도|연기군':'세종시|세종시','경상남도|통합창원시':'경상남도|창원시','충청북도|통합청주시':'충청북도|청주시'}
sd={c:SH[n] for c,n in D[['code','n']].drop_duplicates().values if n in SH}
nat=D[D.n=='전국'].pivot_table(index='year',columns='sex',values='v',aggfunc='sum')
G=D[~D.n.isin(list(SH)+['전국'])|D.n.eq('세종특별자치시')];rows=[];un=set()
for r in G.itertuples():
    if r.n=='세종특별자치시':rows.append(('29010',r.year,r.sex,'시군구',r.v,r.dash,r.code));continue
    p=[c for c in sd if r.code.startswith(c) and c!=r.code];s=sd[max(p,key=len)] if p else None;role='시군구';t=None
    if s=='세종시':continue
    for x in CITY:
        if r.n.startswith(x) and r.n!=x and r.n.endswith('구'):t,role=cd.get(f'{s}|{x}'),'일반구';break
    else:
        nm='창원시' if r.n=='통합창원시' else r.n;t=cd.get(OLD.get(f'{s}|{r.n}',f'{s}|{nm}'))
    if r.n in('원미구','소사구','오정구','상당구','흥덕구','서원구','청원구','의창구','성산구','마산합포구','마산회원구','진해구'):role='일반구';t=cd.get(f'{s}|'+('부천시' if s=='경기도' else '청주시' if s=='충청북도' else '창원시'))
    if t is None:un.add((r.code,r.n,s))
    else:rows.append((t,r.year,r.sex,role,r.v,r.dash,r.code))
x=pd.DataFrame(rows,columns='t year sex role v dash code'.split())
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
out.rename_axis(['sigungu_cd','year']).reset_index().to_csv(f'{O}/패널/TRANS_결과_E_v1.csv',index=False,encoding='utf-8-sig')
db=sqlite3.connect('file:'+os.environ['REFERENCE_DB']+'?mode=ro',uri=True)
b=pd.read_sql("select fbd_region,year,cases,E from disease_panel where tag='TRANS'",db);b['t']=b.fbd_region.map(N).map({N(a):c for a,c in zip(K.fbd_region,K.sigungu_cd)})
z=out.join(b.set_index(['t','year'])[['cases','E']].rename(columns={'cases':'db_cases','E':'db_E'}))
print('DB 대조: 칸',int(z.db_cases.notna().sum()),'cases 다름',int((z.cases!=z.db_cases).sum()),'| E_sexage/DB E 범위',(z.E_sexage/z.db_E).min(),(z.E_sexage/z.db_E).max(),'| E_age/DB E',(z.E_age/z.db_E).min(),(z.E_age/z.db_E).max())
print(z[z.cases!=z.db_cases].head(10))
for c in['29010','33040','38110','39010','39020','31050']:
    print(c,K.set_index('sigungu_cd').key.get(c),out.loc[c].cases.tolist() if c in out.index.get_level_values(0) else '없음')
print('연도별 사망',C.groupby('year').sum().astype(int).to_dict())
