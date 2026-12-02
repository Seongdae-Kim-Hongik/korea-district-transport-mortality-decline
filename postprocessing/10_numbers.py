import os, json, numpy as np, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
def hu(x, d=0):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
R = os.environ["PROJECT_ROOT"].rstrip("/") + "/"; O = R + "원고/out/"
M = pd.read_csv(R + "요약/주모형.csv"); C = pd.read_csv(R + "요약/모형별_계수.csv"); K = pd.read_csv(R + "요약/강건성_개수.csv")
F = pd.read_csv(R + "요약/적합도_전체.csv"); P = pd.read_csv(R + "요약/예측점검_CPO_PIT.csv")
T = pd.read_csv(R + "기술분석/01_전국_직접표준화율.csv"); Q = pd.read_csv(R + "기술분석/02_5분위_감소.csv"); S = json.load(open(R + "기술분석/03_요약.json")); Q["quintile"] = Q.quintile.astype(str)
D = pd.read_csv(R + "패널/TRANS_결과_E_v1.csv", dtype={"sigungu_cd": str}); pan = pd.read_csv(R + "panel.csv", dtype={"sigungu_cd": str})
N = {}
f3 = lambda x: float(hu(x, 3))
for r in M.itertuples(): N["main_" + r.variable] = dict(irr=f3(r.irr), lo=f3(r.irr_lo), hi=f3(r.irr_hi), cred=int(r.credible))
for r in K.itertuples(): N.setdefault("rob_" + r.variable, {})[r.group] = dict(n=int(r.n_models), cred_same=int(r.n_credible_same), same=int(r.n_same_direction), meets=int(r.meets))
for v in K.variable.unique():
    g = K[K.variable == v]; N["robust_" + v] = int(g.meets.all() and g.main_credible.all())
    c = C[(C.variable == v) & C.group.notna()]; N["allgroups_" + v] = dict(n=int(len(c)), cred=int(c.credible.sum()), same=int(c.same_direction.sum()))
def co(i, v): x = C[(C.id == i) & (C.variable == v)].iloc[0]; return dict(irr=f3(x.irr), lo=f3(x.irr_lo), hi=f3(x.irr_hi), cred=int(x.credible))
for i in ["S_edu2015_2020", "S_2016_2024", "Y_drop2024", "A_edu_fixed2015", "WB_within_between", "S_E_crude", "STR_KH4", "STR_nospatial"]: N["eduxt_" + i] = co(i, "university_graduate_share_xt")
N["eduxt_A_xt_baseline"] = co("A_xt_baseline", "university_graduate_share_xt0"); N["recxt_A_xt_baseline"] = co("A_xt_baseline", "general_recipient_rate_xt0")
for i in ["STR_nospatial", "A_no_pop80", "S_E_crude", "NC_fires"]: N["recxt_" + i] = co(i, "general_recipient_rate_xt")
N["nc_fires"] = co("NC_fires", "fires_per_10000"); N["tci"] = co("A_tci_added", "traffic_culture_index"); N["alone"] = co("A_alone_added", "living_alone_elderly")
for w in ["W1_2011_15", "W2_2016_19", "W3_2020_24"]: N["edu_" + w] = co(w, "university_graduate_share")
w = F.set_index("id"); N["waic"] = {i: float(hu(w.loc[i, "waic"], 1)) for i in ["MAIN", "LIK_poisson", "LIK_poisson_olre", "STR_KH4", "STR_typeI", "STR_nospatial", "A_level_only"]}
N["n_models"] = int(len(F)); N["n_success"] = int((F.status == "성공").sum()); N["pit_min"] = int(P.filter(like="pit_bin").min(axis=1).iloc[0]); N["pit_max"] = int(P.filter(like="pit_bin").max(axis=1).iloc[0])
t = T.set_index(["sex", "year"])
for sx, k in (("계", "all"), ("남자", "men"), ("여자", "women")):
    for y in (2011, 2024): N[f"dsr_{k}_{y}"] = dict(rate=hu(float(t.loc[(sx, y), "dsr"]), 2), lo=hu(float(t.loc[(sx, y), "lo"]), 2), hi=hu(float(t.loc[(sx, y), "hi"]), 2), deaths=int(t.loc[(sx, y), "deaths"]))
    a = S["apc"][sx]; N[f"apc_{k}"] = dict(apc=hu(a["APC"], 1), lo=hu(a["lo"], 1), hi=hu(a["hi"], 1))
for r in Q.itertuples():
    k = {"계": "all", "남자": "men", "여자": "women"}[r.sex]; N[f"q_{k}_{r.quintile}"] = dict(n=int(r.n_districts), d1=int(r.deaths_1113), d2=int(r.deaths_2224), r1=hu(r.rate_1113, 1), r2=hu(r.rate_2224, 1), ratio=hu(r.ratio, 2), rlo=hu(r.ratio_lo, 2), rhi=hu(r.ratio_hi, 2), diff=hu(r.diff, 1))
    N[f"rho_{k}"] = hu(r.spearman_rho, 2)
for k, sx in (("all", "계"), ("men", "남자"), ("women", "여자")):
    q = Q[Q.sex == sx].set_index("quintile"); out = {}
    for per, dc, rc in (("1113", "deaths_1113", "rate_1113"), ("2224", "deaths_2224", "rate_2224")):
        rr = q.loc["5", rc] / q.loc["1", rc]
        a5, a1 = (q.loc["5", dc], q.loc["1", dc]); se = np.sqrt(1 / a5 + 1 / a1); out[per] = dict(rr=hu(rr, 2), lo=hu(rr * np.exp(-1.96 * se), 2), hi=hu(rr * np.exp(1.96 * se), 2), rd=hu(q.loc["5", rc] - q.loc["1", rc], 1))
    se = np.sqrt(sum(1 / q.loc[i, c] for i in ("1", "5") for c in ("deaths_1113", "deaths_2224"))); rrr = (out["2224"]["rr"] and (q.loc["5", "rate_2224"] / q.loc["1", "rate_2224"]) / (q.loc["5", "rate_1113"] / q.loc["1", "rate_1113"]))
    out["ratio_of_rr"] = dict(est=hu(rrr, 2), lo=hu(rrr * np.exp(-1.96 * se), 2), hi=hu(rrr * np.exp(1.96 * se), 2)); N["gap_" + k] = out
N["cells"] = int(len(D)); N["cells_fit"] = int(pan.fit.sum()); N["districts"] = int(D.sigungu_cd.nunique()); N["deaths_total"] = int(D.cases.sum()); N["deaths_fit"] = int(pan.loc[pan.fit == 1, "cases"].sum())
N["zero_cells"] = int((D.cases == 0).sum()); N["lt5_cells"] = int((D.cases < 5).sum()); N["male_share"] = hu(100 * D.cases_m.sum() / D.cases.sum(), 1); N["median_cell"] = float(D.cases.median())
st = pd.read_csv(R + "자료대조/21_변수_칸상태.csv"); N["edu_flags"] = json.loads(st.set_index("변수").loc["university_graduate_share", "칸상태"])
mv = st.set_index("변수"); N["cov_sd"] = {v: hu(float(mv.loc[v, "표준편차"]), 3) for v in mv.index}; N["cov_mean"] = {v: hu(float(mv.loc[v, "평균"]), 3) for v in mv.index}
assert N["n_models"] == 58 and N["n_success"] == 58 and N["cells"] == 3206 and N["districts"] == 229 and N["zero_cells"] >= 0
assert all(N[f"gap_{k}"]["1113"]["rr"] > 1 for k in ("all", "men", "women"))
json.dump(N, open(O + "numbers.json", "w"), ensure_ascii=False, indent=1); print(len(N), "keys"); print(json.dumps({k: N[k] for k in ["gap_all", "gap_men", "gap_women", "apc_all", "dsr_all_2011", "dsr_all_2024"]}, indent=0))
