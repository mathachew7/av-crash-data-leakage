"""Round 3 post-hoc description (added AFTER the round 3 results were seen; it changes no metric).

The frozen leaky-term removal lowered narrative-model AUROC only a little, so this script lists which
narrative tokens still carry the outcome: for each population and task it fits the frozen text_noleak
model (TF-IDF + logistic regression, config_r3.json) once on all P_clean rows and writes the 15
n-grams with the largest positive and the 15 with the largest negative coefficients.
Descriptive only: no split, no metric, nothing is tuned.
Output: results/r3_posthoc_tokens.json
"""
from __future__ import annotations

import numpy as np

import round3 as R
import sgo_lib as L


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    cfg = L.load_config()
    cfg3 = R.load_cfg3()
    v = cfg3["text_features"]["vectorizer"]
    out = {"status": "post-hoc, descriptive only, added after round 3 results were seen", "populations": {}}
    for pname, spec in (("primary_archive_ADS", cfg3["populations"]["primary"]),
                        ("secondary_current_ADS", cfg3["populations"]["secondary_replication"])):
        pop = R.build_population(spec["snapshot"], spec["kind"], cfg)
        out["populations"][pname] = {}
        for task in R.TASKS:
            y = pop["labels"][task].loc[pop["clean"].index]
            keep = y == y
            txt = R.strip_terms(pop["text"].loc[pop["clean"].index][keep].tolist(), cfg3["leaky_terms"][task])
            yy = y[keep].astype(int).to_numpy()
            vec = TfidfVectorizer(lowercase=v["lowercase"], ngram_range=tuple(v["ngram_range"]), min_df=v["min_df"],
                                  max_features=v["max_features"], sublinear_tf=v["sublinear_tf"],
                                  token_pattern=v["token_pattern"])
            A = vec.fit_transform(txt)
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="liblinear",
                                   random_state=cfg3["splits"]["model_seed"]).fit(A, yy)
            terms = vec.get_feature_names_out()
            coef = m.coef_[0]
            order = np.lexsort((terms, -coef))
            order_neg = np.lexsort((terms, coef))
            out["populations"][pname][task] = {
                "rows": int(len(yy)), "positives": int(yy.sum()), "vocabulary": int(len(terms)),
                "top_positive": [[str(terms[i]), round(float(coef[i]), 4)] for i in order[:15]],
                "top_negative": [[str(terms[i]), round(float(coef[i]), 4)] for i in order_neg[:15]]}
    L.write_json(out, "r3_posthoc_tokens.json")
    print("post-hoc tokens done")


if __name__ == "__main__":
    main()
