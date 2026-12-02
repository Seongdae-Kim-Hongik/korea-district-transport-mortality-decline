import os, json, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
def hu(x, d=0):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
R = os.environ["PROJECT_ROOT"].rstrip("/") + "/"; f = R + "원고/out/numbers.json"; N = json.load(open(f))
D = pd.read_csv(R + "패널/TRANS_결과_E_v1.csv", dtype={"sigungu_cd": str}); K = pd.read_csv(os.environ["COMMON_DIR"].rstrip("/") + "/02_경계/DB_229코드.csv", dtype=str).set_index("sigungu_cd").key
s = lambda y: D[D.year.isin(y)].groupby("sigungu_cd")[["cases", "E_sexage"]].sum().pipe(lambda x: x.cases / x.E_sexage)
s1, s2 = s([2011, 2012, 2013]), s([2022, 2023, 2024]); q1 = pd.qcut(s1.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]); q2 = pd.qcut(s2.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
typ = K.reindex(s1.index).str.split("|").str[1].str[-1]; sido = K.reindex(s1.index).str.split("|").str[0]
cap = sido.isin(["서울시", "인천시", "경기도"]); metro = sido.isin(["서울시", "부산시", "대구시", "인천시", "광주시", "대전시", "울산시"])
N["comp"] = dict(q5_n=int((q1 == 5).sum()), q5_gun=int(((q1 == 5) & (typ == "군")).sum()), q5_capital=int(((q1 == 5) & cap).sum()), q1_n=int((q1 == 1).sum()), q1_gu=int(((q1 == 1) & (typ == "구")).sum()), q1_capital=int(((q1 == 1) & cap).sum()),
                 stay_q5=int(((q1 == 5) & (q2 == 5)).sum()), stay_q1=int(((q1 == 1) & (q2 == 1)).sum()), p90p10_1=hu(float(s1.quantile(.9) / s1.quantile(.1)), 1), p90p10_2=hu(float(s2.quantile(.9) / s2.quantile(.1)), 1))
C = pd.read_csv(R + "요약/모형별_계수.csv"); w = C[C.id == "WB_within_between"].set_index("variable")
for v in ["university_graduate_share_b", "university_graduate_share_w", "walking_rate_b", "walking_rate_w", "general_recipient_rate_b", "general_recipient_rate_w"]:
    x = w.loc[v]; N["wb_" + v] = dict(irr=hu(float(x.irr), 3), lo=hu(float(x.irr_lo), 3), hi=hu(float(x.irr_hi), 3), cred=int(x.credible))
T = pd.read_csv(R + "기술분석/01_전국_직접표준화율.csv").set_index(["sex", "year"])
for y in (2019, 2022, 2023):
    N[f"dsr_all_{y}"] = dict(rate=hu(float(T.loc[("계", y), "dsr"]), 2), lo=hu(float(T.loc[("계", y), "lo"]), 2), hi=hu(float(T.loc[("계", y), "hi"]), 2), deaths=int(T.loc[("계", y), "deaths"]))
x = C[(C.id == "S_x2020_21") & (C.variable == "university_graduate_share_xt")].iloc[0]
N["eduxt_S_x2020_21"] = dict(irr=hu(float(x.irr), 3), lo=hu(float(x.irr_lo), 3), hi=hu(float(x.irr_hi), 3), cred=int(x.credible))
mo = dict(l.strip().split(",") for l in open(R + "사후점검/01_resid_moran.csv"))
N["moran"] = dict(I=float(mo["pooled_I"]), p=float(mo["p_perm"]), ymin=float(mo["year_I_min"]), ymax=float(mo["year_I_max"]))
for i in ("S_E_crude", "A_no_pop80"):
    x = C[(C.id == i) & (C.variable == "pop80_share_xt")].iloc[0]; N["p80xt_" + i] = dict(irr=hu(float(x.irr), 3), lo=hu(float(x.irr_lo), 3), hi=hu(float(x.irr_hi), 3), cred=int(x.credible))
F = pd.read_csv(R + "요약/적합도_전체.csv").set_index("id"); P = pd.read_csv(R + "요약/예측점검_CPO_PIT.csv").set_index("id")
N["p_eff"] = {i: hu(F.loc[i, "p_eff"], 0) for i in ("MAIN", "LIK_poisson", "LIK_poisson_olre")}
N["waic"]["STR_pcA"] = hu(F.loc["STR_pcA", "waic"], 1)
N["cpo"] = dict(mean_neg_log=hu(P.loc["MAIN", "mean_neg_log_cpo"], 3), failures=int(P.loc["MAIN", "n_failure_or_missing"]), n=int(P.loc["MAIN", "n_used"]))
for i in ("STR_nospatial", "STR_sidoyear"):
    for v in ("high_risk_drinking", "walking_rate", "general_recipient_rate", "general_hosp_per100k", "university_graduate_share_xt"):
        x = C[(C.id == i) & (C.variable == v)].iloc[0]; N[f"{i}_{v}"] = dict(irr=hu(x.irr, 3), lo=hu(x.irr_lo, 3), hi=hu(x.irr_hi, 3), cred=int(x.credible))
x = C[(C.id == "WB_within_between") & (C.variable == "university_graduate_share_xt")].iloc[0]; N["eduxt_WB"] = dict(irr=hu(x.irr, 3), lo=hu(x.irr_lo, 3), hi=hu(x.irr_hi, 3), cred=int(x.credible))
u = C[(C.variable == "university_graduate_share") & C.group.notna()]; N["edu_level_range"] = dict(lo=hu(u.irr.min(), 2), hi=hu(u.irr.max(), 2), n=int(len(u)))
HYP = ["high_risk_drinking", "walking_rate", "hit_and_run_rate", "general_recipient_rate", "university_graduate_share", "general_hosp_per100k", "urban_population_share_xt", "general_recipient_rate_xt", "university_graduate_share_xt", "pop80_share_xt"]
N["n_hyp"] = len(HYP); N["n_hyp_cred_main"] = int(sum(N["main_" + v]["cred"] for v in HYP)); N["chance_expected"] = hu(0.05 * len(HYP), 1)
for sx, k in (("계", "all"), ("남자", "men"), ("여자", "women")):
    for y in (2011, 2024): N[f"dsr_{k}_{y}"].update(rate1=hu(T.loc[(sx, y), "dsr"], 1))
N["decline_pct"] = int(hu(100 * (1 - T.loc[("계", 2024), "dsr"] / T.loc[("계", 2011), "dsr"]), 0))
N["n_zero_fit"] = int((pd.read_csv(R + "panel.csv").query("fit == 1").cases == 0).sum())
assert N["n_models"] == 58 and N["n_success"] == 58 and N["districts"] == 229 and N["cells_fit"] == 3200
assert N["comp"]["q5_n"] == N["comp"]["q1_n"] == 46 and N["n_hyp_cred_main"] == 3 and N["cpo"]["failures"] == 0
assert N["edu_level_range"]["hi"] < 1 and N["eduxt_WB"]["lo"] > 1 and N["STR_sidoyear_university_graduate_share_xt"]["lo"] > 1
json.dump(N, open(f, "w"), ensure_ascii=False, indent=1); print(N["comp"])
