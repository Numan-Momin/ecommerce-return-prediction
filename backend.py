import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

def generate_dataset(csv_path: str = "advanced_ecommerce.csv", rows: int = 5000) -> pd.DataFrame:
    """Generate a synthetic e-commerce returns dataset and save it to CSV."""
    np.random.seed(42)
    random.seed(42)

    categories = ["Electronics", "Clothing", "Home", "Books", "Sports", "Beauty & Personal Care", "Toys & Games"]
    cities = ["Mumbai", "Delhi", "Bangalore", "Pune", "Hyderabad"]
    payment_methods = ["UPI", "COD", "Card"]

    data = []
    for i in range(rows):
        price = round(np.random.uniform(100, 5000), 2)
        rating = round(np.random.uniform(1, 5), 1)
        delivery_days = np.random.randint(1, 10)
        discount = round(np.random.uniform(0, 40), 2)
        customer_age = np.random.randint(18, 60)
        order_freq = np.random.randint(1, 20)
        quality = round(np.random.uniform(1, 5), 1)

        category = random.choice(categories)
        city = random.choice(cities)
        payment = random.choice(payment_methods)

        return_prob = 0.2
        if rating < 2.5:
            return_prob += 0.3
        if delivery_days > 6:
            return_prob += 0.2
        if quality < 2.5:
            return_prob += 0.3
        if discount > 25:
            return_prob += 0.1
        if category in ["Clothing", "Beauty & Personal Care"]:
            return_prob += 0.15
        if category == "Books":
            return_prob -= 0.1
        if category in ["Toys & Games", "Sports"]:
            return_prob += 0.12
        if order_freq > 10:
            return_prob -= 0.1

        return_prob = min(max(return_prob, 0), 1)
        returned = int(random.random() < return_prob)

        data.append([
            f"U{i}", f"P{i}", category, price, rating,
            delivery_days, discount, customer_age,
            order_freq, quality, city, payment, returned
        ])

    columns = [
        "user_id",
        "product_id",
        "category",
        "price",
        "rating",
        "delivery_days",
        "discount",
        "customer_age",
        "order_frequency",
        "product_quality",
        "city",
        "payment_method",
        "return_status",
    ]

    df = pd.DataFrame(data, columns=columns)
    df.to_csv(csv_path, index=False)
    print(f"✅ Dataset Generated: {csv_path}")
    return df

def train_model(csv_path: str = "advanced_ecommerce.csv"):
    """Train the return prediction model and return the model plus label encoders."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
        # If file is empty or missing expected columns, treat as empty
        if df.empty or "return_status" not in df.columns:
            raise pd.errors.EmptyDataError
        print("\n✅ Dataset Loaded:", df.shape)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        print(f"⚠️ Dataset at {csv_path} is empty or malformed. Regenerating...")
        generate_dataset(csv_path)
        df = pd.read_csv(csv_path)
        print("\n✅ Dataset Loaded after regeneration:", df.shape)

    le_cat = LabelEncoder()
    le_city = LabelEncoder()
    le_pay = LabelEncoder()

    df["category"] = le_cat.fit_transform(df["category"])
    df["city"] = le_city.fit_transform(df["city"])
    df["payment_method"] = le_pay.fit_transform(df["payment_method"])

    df["price_per_day"] = df["price"] / df["delivery_days"]
    df["value_score"] = df["rating"] / df["price"]
    df["delivery_risk"] = df["delivery_days"] / df["rating"]

    features = [
        "price",
        "category",
        "rating",
        "delivery_days",
        "discount",
        "customer_age",
        "order_frequency",
        "product_quality",
        "city",
        "payment_method",
        "price_per_day",
        "value_score",
        "delivery_risk",
    ]

    X = df[features]
    y = df["return_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        tree_method="hist",
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    # Use early stopping to avoid long training times and allow interruption
    try:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=10,
            verbose=False,
        )
    except TypeError:
        # Fallback if certain xgboost versions don't support early_stopping_rounds in sklearn API
        model.fit(X_train, y_train)
    print("✅ Model Trained")

    prob = model.predict_proba(X_test)[:, 1]
    y_pred = (prob > 0.4).astype(int)

    print("\n📊 Accuracy:", accuracy_score(y_test, y_pred))
    print("\n📄 Report:\n", classification_report(y_test, y_pred))

    return model, le_cat, le_city, le_pay

def normalize_value(value: float, default: float = 0.0) -> float:
    return default if np.isnan(value) or np.isinf(value) else value

def prediction_system(model, le_cat, le_city, le_pay):
    """Run a simple interactive prediction loop."""
    label_maps = {
        "category": {label: int(code) for code, label in enumerate(le_cat.classes_)},
        "city": {label: int(code) for code, label in enumerate(le_city.classes_)},
        "payment_method": {label: int(code) for code, label in enumerate(le_pay.classes_)},
    }

    while True:
        print("\n==============================")
        print("Enter Product Details (or type exit)")

        cat = input("Category: ").strip()
        if cat.lower() == "exit":
            break

        price = float(input("Price: ").strip())
        rating = float(input("Rating: ").strip())
        delivery = int(input("Delivery Days: ").strip())
        discount = float(input("Discount: ").strip())
        age = int(input("Customer Age: ").strip())
        freq = int(input("Order Frequency: ").strip())
        quality = float(input("Product Quality: ").strip())
        city = input("City: ").strip()
        payment = input("Payment: ").strip()

        price_per_day = normalize_value(price / delivery)
        value_score = normalize_value(rating / max(price, 1e-6))
        delivery_risk = normalize_value(delivery / max(rating, 1e-6))

        cat_val = label_maps["category"].get(cat, 0)
        city_val = label_maps["city"].get(city, 0)
        pay_val = label_maps["payment_method"].get(payment, 0)

        prob = model.predict_proba([
            [
                price,
                cat_val,
                rating,
                delivery,
                discount,
                age,
                freq,
                quality,
                city_val,
                pay_val,
                price_per_day,
                value_score,
                delivery_risk,
            ]
        ])[0][1]

        print("\n🔍 Return Probability:", round(prob * 100, 2), "%")

        if prob > 0.6:
            disc = 25
        elif prob > 0.4:
            disc = 15
        elif prob > 0.25:
            disc = 10
        else:
            disc = 5

        print("💰 Suggested Discount:", disc, "%")

        if prob > 0.5:
            print("⚠️ Reduce Stock")
        elif prob > 0.3:
            print("⚖️ Maintain Stock")
        else:
            print("✅ Increase Stock")

    print("\n✅ System Closed")

def main():
    csv_path = "advanced_ecommerce.csv"
    if not Path(csv_path).exists():
        generate_dataset(csv_path)

    model, le_cat, le_city, le_pay = train_model(csv_path)
    prediction_system(model, le_cat, le_city, le_pay)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train/evaluate return-prediction model")
    parser.add_argument("--no-interactive", action="store_true", help="Train model but skip interactive prompt")
    args = parser.parse_args()

    csv_path = "advanced_ecommerce.csv"
    if not Path(csv_path).exists():
        generate_dataset(csv_path)

    model, le_cat, le_city, le_pay = train_model(csv_path)

    if not args.no_interactive:
        prediction_system(model, le_cat, le_city, le_pay)
    else:
        print("✅ Training complete (interactive prompt skipped).")

# End of file
