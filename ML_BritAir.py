"""British Airways: simple booking insights and prediction model."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Read the Excel file (keep it in the same folder as this script).
file = Path(__file__).with_name("customer_booking.xlsx")
df = pd.read_excel(file)
print(f"\nDATA: {len(df):,} rows, {df.shape[1]} columns")
print("Missing values:", df.isna().sum().sum())
print("Exact duplicates:", df.duplicated().sum())
df = df.drop_duplicates().copy()
print(f"Booking completion: {df['booking_complete'].mean():.1%}")
results = file / "ba_insights"
results.mkdir(exist_ok=True)
# 2. Analyze ALL countries, not just the first eight.
countries = df.groupby("booking_origin").agg(
    bookings=("booking_complete", "size"),
    completed=("booking_complete", "sum"),
    rate=("booking_complete", "mean"))
countries["rate_pct"] = (countries["rate"] * 100).round(2)
countries.sort_values("bookings", ascending=False).to_csv(results / "all_countries.csv")
print(f"\nCOUNTRIES: {len(countries)} total (ALL saved to all_countries.csv)")
print(countries.nlargest(20, "bookings")[["bookings", "rate_pct"]].to_string())
countries["completed"] = (countries["count"] * countries["mean"]).round().astype(int)
countries["rate_pct"] = (countries["mean"] * 100).round(2)

print("\nTop 8 Countries by Booking Completion Rate:")
print(countries[["count", "completed", "rate_pct"]].head(8))
large = countries[countries["bookings"] >= 100]
print(f"\nCountries with at least 100 bookings: {len(large)}")
large.sort_values("rate_pct").tail(20)["rate_pct"].plot(kind="barh", figsize=(9, 7))
plt.xlabel("Booking completion rate (%)")
plt.title("Booking rate by country (minimum 100 bookings)")
plt.tight_layout()
plt.savefig(results / "countries.png")
plt.close()
# 3. Compare customer preferences, channels, trip types and weekdays.
segments = []
for col in ["sales_channel", "trip_type", "flight_day", "wants_extra_baggage",
            "wants_preferred_seat", "wants_in_flight_meals"]:
    stats = df.groupby(col)["booking_complete"].agg(["count", "mean"])
    stats["rate_pct"] = (stats["mean"] * 100).round(2)
    print(f"\nBOOKING RATE BY {col.upper()}:\n", stats[["count", "rate_pct"]])
    for value, row in stats.iterrows():
        segments.append([col, str(value), int(row["count"]), row["rate_pct"]])
pd.DataFrame(segments, columns=["feature", "group", "bookings", "rate_pct"]).to_csv(
    results / "customer_segments.csv", index=False)
# 4. Explore booking lead time and length of stay (days).
df["lead_group"] = pd.cut(df["purchase_lead"], [-1, 7, 30, 90, 180, float("inf")],
                           labels=["0-7", "8-30", "31-90", "91-180", "181+"])
df["stay_group"] = pd.cut(df["length_of_stay"], [-1, 3, 7, 14, 30, float("inf")],
                           labels=["0-3", "4-7", "8-14", "15-30", "31+"])
for col, chart in [("lead_group", "lead_time.png"), ("stay_group", "length_of_stay.png")]:
    stats = df.groupby(col, observed=True)["booking_complete"].agg(["count", "mean"])
    print(f"\n{col.upper()} (counts and booking rate):\n", stats.round(3))
    stats.to_csv(results / f"{col}.csv")
    (stats["mean"] * 100).plot(kind="bar", figsize=(7, 4))
    plt.ylabel("Booking completion rate (%)")
    plt.title(col.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(results / chart)
    plt.close()
routes = df.groupby("route")["booking_complete"].agg(["count", "mean"])
routes.sort_values("count", ascending=False).to_csv(results / "all_routes.csv")
print("\nTOP 10 ROUTES BY VOLUME:\n", routes.nlargest(10, "count").round(3))
# 6. Random Forest with 5-fold cross-validation.
X = df.drop(columns=["booking_complete", "lead_group", "stay_group"])
y = df["booking_complete"]
text_cols = X.select_dtypes(include="object").columns
preprocess = ColumnTransformer([("text", OneHotEncoder(handle_unknown="ignore"), text_cols)],
                               remainder="passthrough")
model = Pipeline([("prepare", preprocess), ("forest", RandomForestClassifier(
    n_estimators=50, max_depth=12, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1))])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print("\n5-FOLD ROC-AUC:", scores.round(3), "Mean:", round(scores.mean(), 3))
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)[:, 1]
print("TEST ROC-AUC:", round(roc_auc_score(y_test, probs), 3))
print("\nCLASSIFICATION REPORT:\n", classification_report(y_test, model.predict(X_test)))
sample = X_test.sample(n=250, random_state=42)
importance = permutation_importance(model, sample, y_test.loc[sample.index],
                                    scoring="roc_auc", n_repeats=2, random_state=42)
rank = pd.Series(importance.importances_mean, index=X.columns).sort_values(ascending=False)
print("\nTOP MODEL FEATURES:\n", rank.head(10).round(3))
rank.to_csv(results / "feature_importance.csv", header=["importance"])
rank.head(10).sort_values().plot(kind="barh", figsize=(8, 5))
plt.xlabel("Decrease in ROC-AUC when shuffled")
plt.tight_layout()
plt.savefig(results / "feature_importance.png")
plt.close()
print("\nDONE: charts and CSV reports are in the ba_insights folder.")
top_features = ranking.nlargest(8).sort_values()

top_features.plot(kind="barh", color="steelblue")

plt.xlabel("Decrease in ROC-AUC")
plt.ylabel("Customer Booking Variables")
plt.title("British Airways - Feature Importance")

plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("Feature importance chart saved!")