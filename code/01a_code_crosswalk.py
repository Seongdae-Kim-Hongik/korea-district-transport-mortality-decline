\
\
\
import os,pandas as pd
H=os.environ["COMMON_DIR"];O=os.environ["PROJECT_ROOT"]
DB=set(pd.read_csv(f'{H}/02_경계/DB_229코드.csv',dtype=str).sigungu_cd);assert len(DB)==229
D=pd.read_csv(f'{O}/자료/raw_DT_1B34E13_운수사고.csv',dtype=str,encoding='utf-8-sig')
D=D[(D.ITM_ID=='T1')&D.PRD_DE.between('2011','2024')]
ALIAS={'22520':'37310','23090':'23030','31320':'31280','33040':'33010','33310':'33010','34320':'29010','34390':'34080','38010':'38110'}
DROP=['31310','31330','31340','31360','34400','38020','38021','38022','38040','39310','39320']
def tgt(c):
    if c in ALIAS:return ALIAS[c],'C 통합·개칭'
    if c in DB:return c,'A 그대로'
    if len(c)==5 and c[2]>='5' and c[-1]=='0' and str(int(c)-200) in DB:return str(int(c)-200),'B 2023 군 코드'
    return None,None
rows=[]
for c,g in D.groupby('C2'):
    nz=int((pd.to_numeric(g.DT.replace('-','0'))>0).sum());yr=(g.PRD_DE.min(),g.PRD_DE.max());nm=g.C2_NM.iloc[0]
    if len(c)==2:continue
    if c in DROP:
        assert nz==0,(c,nz);rows.append((c,'','제외','E 폐지 코드(값 0)',*yr,nm));continue
    t,r=tgt(c);role='시군구'
    if t is None and c[-1]!='0':
        t,r=tgt(c[:4]+'0');role='일반구';r='D 일반구→상위 시('+(r or '')+')'
    assert t in DB,(c,nm);rows.append((c,t,role,r,*yr,nm))
X=pd.DataFrame(rows,columns='kosis_code sigungu_cd role rule first_year last_year kosis_name_check'.split())
assert set(X[X.role=='시군구'].sigungu_cd)==DB
os.makedirs(f'{O}/코드표',exist_ok=True);X.to_csv(f'{O}/코드표/TRANS_KOSIS_C2_229대응.csv',index=False,encoding='utf-8-sig')
print(len(X),'코드 |',X.groupby(['role','rule']).size().to_dict())
