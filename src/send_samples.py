import httpx

from src.data_prep import load_data, split_data

API_URL = "http://localhost:8000/predict"


def main(n_genuine=5, n_fraud=5):
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # use TEST rows only, so the model has never seen them
    genuine = X_test[y_test == 0].sample(n_genuine, random_state=1)
    fraud = X_test[y_test == 1].sample(n_fraud, random_state=1)

    for label, rows in (("genuine", genuine), ("fraud", fraud)):
        for _, row in rows.iterrows():
            response = httpx.post(API_URL, json=row.to_dict(), timeout=10)
            data = response.json()
            print(f"real={label:8} status={response.status_code} "
                  f"probability={data.get('fraud_probability', 'n/a')} flagged={data.get('is_fraud', 'n/a')}")


if __name__ == "__main__":
    main()
