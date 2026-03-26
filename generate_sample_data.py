
import pandas as pd, numpy as np

def generate(n=2000):
    np.random.seed(42)
    income_map = {"<25K":1,"25-50K":2,"50K-1L":3,"1L-2L":4,"2L+":5}
    income_group = np.random.choice(list(income_map.keys()), n)
    income_num = np.array([income_map[i] for i in income_group])
    trust = np.round(np.random.uniform(1,5,n),2)
    noise = np.random.normal(0,20000,n)
    max_spend = (income_num * 50000 + trust*10000 + noise).clip(5000,300000).astype(int)
    interest = ((income_num + trust/2 + np.random.randn(n)) > 4).astype(int)

    df = pd.DataFrame({
        "age_group": np.random.choice(["18-24","25-34","35-44","45+"], n),
        "income_group": income_group,
        "city_tier": np.random.choice(["Tier 1","Tier 2","Tier 3"], n),
        "purchase_frequency": np.random.choice(["Never","Rarely","Occasionally","Frequently"], n),
        "preowned_willingness": np.random.choice(["Definitely","Maybe","No"], n),
        "auth_importance": np.random.choice(["Low","Medium","High"], n),
        "discount_threshold": np.random.choice(["0%","10-20%","20-40%","40%+"], n),
        "trust_score": trust,
        "max_spend": max_spend,
        "luxe_loop_interest": interest
    })
    df.to_csv("sample_training_data.csv", index=False)

if __name__=="__main__":
    generate()
