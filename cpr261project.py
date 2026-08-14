import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

#VERİ ÖN İŞLEME

#veri setini okuma
print("Dataset is loading and preprocessing is starting...")

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ai_vs_human_content_v2_20000.csv"
)

df = pd.read_csv(DATASET_PATH)

#boş label satırları silme
df = df.dropna(subset=['label'])

#label değerlerini sayıya çevirme
df['label'] = df['label'].map({'human': 0, 'ai': 1})

#kullanılacak özellikler
features = [
    'word_count',
    'char_count',
    'complexity_score',
    'is_multiline_code',
    'type',
    'language'
]

X = df[features].copy()
y = df['label']

#true/false değerini 0-1 yapma
X['is_multiline_code'] = X['is_multiline_code'].astype(int)

#yazı olan sütunları sayısal hale getirme
X = pd.get_dummies(X, columns=['type', 'language'], drop_first=True)

#eksik değerleri 0 doldur
X = X.fillna(0)

#LightGBM için sütun isimlerini temizle
X.columns = X.columns.str.replace(r'[^\w]+', '_', regex=True)

#EĞİTİM VE TEST SETLERİNE AYIRMA
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#MODELLERİN EĞİTİLMESİ

print("1. Random Forest is training...")

rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_param_grid,
    cv=3, scoring='f1', n_jobs=-1, verbose=0
)
rf_grid.fit(X_train, y_train)


rf_model = rf_grid.best_estimator_
rf_pred = rf_model.predict(X_test)

print("2. LightGBM is training...")

lgbm_param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'num_leaves': [31, 63]
}

lgbm_grid = GridSearchCV(
    LGBMClassifier(random_state=42, verbose=-1),
    lgbm_param_grid,
    cv=3, scoring='f1', n_jobs=-1, verbose=0
)
lgbm_grid.fit(X_train, y_train)


lgbm_model = lgbm_grid.best_estimator_
lgbm_pred = lgbm_model.predict(X_test)

# 5-fold cross validation
rf_cv = cross_val_score(rf_model, X, y, cv=5, scoring='f1')
lgbm_cv = cross_val_score(lgbm_model, X, y, cv=5, scoring='f1')



#SONUCLARI YAZDIRMA

def metrikleri_yazdir(model_adi, y_gercek, y_tahmin):
    print(f"\n--- {model_adi} RESULTS ---")
    print(f"Accuracy  : {accuracy_score(y_gercek, y_tahmin):.4f}")
    print(f"Precision : {precision_score(y_gercek, y_tahmin, pos_label=1):.4f}")
    print(f"Recall    : {recall_score(y_gercek, y_tahmin, pos_label=1):.4f}")
    print(f"F1 Score  : {f1_score(y_gercek, y_tahmin, pos_label=1):.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_gercek,
        y_tahmin,
        target_names=['Human', 'AI']
    ))

metrikleri_yazdir("RANDOM FOREST", y_test, rf_pred)
metrikleri_yazdir("LIGHTGBM", y_test, lgbm_pred)

#CONFUSION MATRIX GRAFİKLERİ

#Random Forest Confusion Matrix
rf_cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    rf_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Human', 'AI'],
    yticklabels=['Human', 'AI']
)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

#LightGBM Confusion Matrix
lgbm_cm = confusion_matrix(y_test, lgbm_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    lgbm_cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Human', 'AI'],
    yticklabels=['Human', 'AI']
)
plt.title("LightGBM Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

#MODEL KARŞILAŞTIRMA GRAFİĞİ

results = pd.DataFrame({
    'Model': ['Random Forest', 'LightGBM'],
    'Accuracy': [
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, lgbm_pred)
    ],
    'Precision': [
        precision_score(y_test, rf_pred, pos_label=1),
        precision_score(y_test, lgbm_pred, pos_label=1)
    ],
    'Recall': [
        recall_score(y_test, rf_pred, pos_label=1),
        recall_score(y_test, lgbm_pred, pos_label=1)
    ],
    'F1 Score': [
        f1_score(y_test, rf_pred, pos_label=1),
        f1_score(y_test, lgbm_pred, pos_label=1)
    ]
})

print("\n--- MODEL COMPARISON TABLE ---")
print(results)

results.set_index('Model').plot(kind='bar', figsize=(8, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

#FEATURE IMPORTANCE

feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
feature_importance.plot(kind='bar')
plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

#LightGBM feature importance
lgbm_importance = pd.Series(
    lgbm_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
lgbm_importance.plot(kind='bar', color='green')
plt.title("Top 10 Important Features - LightGBM")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()