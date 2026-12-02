\
\
\
import os, re, json, numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
R = os.environ["PROJECT_ROOT"].rstrip("/") + "/"; H = os.environ["COMMON_DIR"]; N = lambda s: re.sub(r'\s', '', str(s))
O = pd.read_csv(R + "패널/TRANS_결과_E_v1.csv", dtype={"sigungu_cd": str})
POP = pd.read_csv(f'{H}/04_패널/성연령인구_229x14_v1.csv', dtype={'t': str}); B = [c for c in POP.columns if c not in ('t', 'year', 'sex')]
L = pd.read_csv(os.environ["SOURCE_DIR"].rstrip("/") + "/DT_1B34E01_national_long.csv", encoding='utf-8-sig'); L = L[L.cause.str.contains('운수사고') & (L['item'] == '사망자수') & L.year.between(2011, 2024)]
def b18(a):
    a = N(a)
    if a in ('0세', '1-4세'): return '0-4'
    if a in ('85-89세', '90세이상'): return '85+'
    m = re.fullmatch(r'(\d+)-(\d+)세', a); return f'{m[1]}-{m[2]}' if m and int(m[2]) - int(m[1]) == 4 and int(m[1]) <= 80 else None
L['band'] = L.age.map(b18); NB = L[L.band.notna() & L.sex.isin(['남자', '여자'])].groupby(['year', 'sex', 'band']).value.sum().unstack()[B]
NP = POP.groupby(['year', 'sex'])[B].sum()
def dsr(d, p, w):
    r = d / p; wi = w / w.sum(); est = (wi * r).sum(); var = (wi ** 2 * d / p ** 2).sum(); wm = (wi / p).max()
    lo = stats.gamma.ppf(.025, est ** 2 / var, scale=var / est) if est > 0 else 0; hi = stats.gamma.ppf(.975, (est + wm) ** 2 / (var + wm ** 2), scale=(var + wm ** 2) / (est + wm))
    return est * 1e5, lo * 1e5, hi * 1e5
rows = []
for y in range(2011, 2025):
    for sx, sl in (('계', ['남자', '여자']), ('남자', ['남자']), ('여자', ['여자'])):
        d = NB.loc[(y, sl), :].values.ravel(); p = NP.loc[(y, sl), :].values.ravel(); w = NP.loc[(2020, sl), :].values.ravel()
        e, lo, hi = dsr(d, p, w); rows.append(dict(year=y, sex=sx, deaths=int(d.sum()), dsr=e, lo=lo, hi=hi))
T = pd.DataFrame(rows); T.to_csv(R + "기술분석/01_전국_직접표준화율.csv", index=False, encoding="utf-8-sig")
apc = {}
for sx in ('계', '남자', '여자'):
    sl = ['남자', '여자'] if sx == '계' else [sx]; D = NB.loc[(slice(None), sl), :].stack().rename('d').reset_index(); D['p'] = NP.loc[(slice(None), sl), :].stack().values
    D = D[D.p > 0]; X = pd.get_dummies(D[['sex', 'band']].astype(str), drop_first=True).astype(float); X['t'] = D.year - 2011; X = sm.add_constant(X)
    f = sm.GLM(D.d, X, family=sm.families.Poisson(), offset=np.log(D.p)).fit(); b, se = f.params['t'], f.bse['t']; disp = f.pearson_chi2 / f.df_resid; se2 = se * np.sqrt(max(1, disp))
    apc[sx] = dict(APC=100 * (np.exp(b) - 1), lo=100 * (np.exp(b - 1.96 * se2) - 1), hi=100 * (np.exp(b + 1.96 * se2) - 1), dispersion=disp)
P = POP.set_index(['t', 'year', 'sex'])[B]
res = []
for sx in ('계', '남자', '여자'):
    sl = ['남자', '여자'] if sx == '계' else [sx]; cc = {'계': 'cases', '남자': 'cases_m', '여자': 'cases_f'}[sx]
    E = 0
    for s_ in sl:
        q_ = P.xs(s_, level='sex'); r_ = (NB.xs(s_, level='sex') / NP.xs(s_, level='sex')).loc[q_.index.get_level_values('year')]
        E = E + pd.Series((q_.values * r_.values).sum(1), index=q_.index)
    C = O.set_index(['sigungu_cd', 'year'])[cc].rename_axis(['t', 'year'])
    R0 = (NB.loc[(slice(2011, 2013), sl), :].groupby(level='sex').sum() / NP.loc[(slice(2011, 2013), sl), :].groupby(level='sex').sum())
    E0 = sum((P.xs(s, level='sex') * R0.loc[s].values).sum(1) for s in sl)
    natcrude = lambda yrs: NB.loc[(slice(yrs[0], yrs[-1]), sl), :].sum().sum() / sum(E0.xs(y, level='year').sum() for y in yrs)
    g = lambda s, yrs: s[s.index.get_level_values('year').isin(yrs)].groupby(level='t').sum()
    c1, c2 = g(C, [2011, 2012, 2013]), g(C, [2022, 2023, 2024]); e1, e2 = g(E, [2011, 2012, 2013]), g(E, [2022, 2023, 2024]); f1, f2 = g(E0, [2011, 2012, 2013]), g(E0, [2022, 2023, 2024])
    sir1, sir2 = c1 / e1, c2 / e2; rho = stats.spearmanr(sir1, sir2)
    q = pd.qcut(sir1.rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
    base = NB.loc[(slice(2011, 2013), sl), :].sum().sum() / NP.loc[(slice(2011, 2013), sl), :].sum().sum() * 1e5
    for k in [1, 2, 3, 4, 5, 'all']:
        m = (q == k) if k != 'all' else pd.Series(True, index=q.index)
        a1, a2, b1, b2 = c1[m].sum(), c2[m].sum(), f1[m].sum(), f2[m].sum()
        r1, r2 = a1 / b1 * base, a2 / b2 * base; se_l = np.sqrt(1 / a1 + 1 / a2); se_d = np.sqrt(a1 / b1 ** 2 + a2 / b2 ** 2) * base
        res.append(dict(sex=sx, quintile=k, n_districts=int(m.sum()), deaths_1113=int(a1), deaths_2224=int(a2), rate_1113=r1, rate_2224=r2,
                        diff=r2 - r1, diff_lo=r2 - r1 - 1.96 * se_d, diff_hi=r2 - r1 + 1.96 * se_d, ratio=r2 / r1, ratio_lo=r2 / r1 * np.exp(-1.96 * se_l), ratio_hi=r2 / r1 * np.exp(1.96 * se_l), spearman_rho=rho[0], spearman_p=rho[1]))
Q = pd.DataFrame(res); Q.to_csv(R + "기술분석/02_5분위_감소.csv", index=False, encoding="utf-8-sig")
gap = []
for sx in ('계', '남자', '여자'):
    z = Q[Q.sex == sx].set_index('quintile')
    gap.append(dict(sex=sx, RR_Q5Q1_1113=z.loc[5, 'rate_1113'] / z.loc[1, 'rate_1113'], RR_Q5Q1_2224=z.loc[5, 'rate_2224'] / z.loc[1, 'rate_2224'], RD_Q5Q1_1113=z.loc[5, 'rate_1113'] - z.loc[1, 'rate_1113'], RD_Q5Q1_2224=z.loc[5, 'rate_2224'] - z.loc[1, 'rate_2224']))
json.dump(dict(apc=apc, gap=gap, std_pop="2020 주민등록 성×18연령 합", note="5분위 율은 2011–13년 전국 성·연령 율로 만든 고정 기준 E로 표준화(간접), 시군구 사인별 연령 자료가 없어 직접표준화 불가"), open(R + "기술분석/03_요약.json", "w"), ensure_ascii=False, indent=1, default=float)
print(T[T.sex == '계'].round(2).to_string(index=False)); print(json.dumps(apc, ensure_ascii=False, default=float, indent=0)); print(Q.round(3).to_string(index=False)); print(pd.DataFrame(gap).round(3).to_string(index=False))
