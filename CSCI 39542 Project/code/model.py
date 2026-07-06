"""
Name: Carlos Aguilar
Email: carlos.aguilar64@stu-mail.hunter.cuny.edu
Resources: NYC Open Data, class notes, Youtube, Textbook for the course
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, roc_auc_score, roc_curve)

df = pd.read_csv('data/nyc311_clean_full.csv')

#eda plots
plt.style.use('seaborn-v0_8-whitegrid')

#complaint volume by type
fig, ax = plt.subplots(figsize=(7,4.5))
df['complaint_type_grp'].value_counts().plot(kind='barh', ax=ax, color='#3B6E8F')
ax.set_xlabel('Number of complaints')
ax.set_title('NYC 311 Complaint Volume by Type')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('outputs/fig1_complaint_volume.png', dpi=150)
plt.close()

#complaint volume by borough
fig, ax = plt.subplots(figsize=(6,4))
df['borough'].value_counts().plot(kind='bar', ax=ax, color='#8F5A3B')
ax.set_ylabel('Number of complaints')
ax.set_title('NYC 311 Complaint Volume by Borough')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('outputs/fig2_complaint_borough.png', dpi=150)
plt.close()

#resolution rate by agency 
agency_res = df.groupby('agency')['is_resolved'].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6,4))
agency_res.plot(kind='bar', ax=ax, color='#3B8F5E')
ax.set_ylabel('Share of complaints Closed')
ax.set_title('Complaint Resolution Rate by Agency')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('outputs/fig3_resolution_by_agency.png', dpi=150)
plt.close()

#histogram of resolution time for Closed complaints
closed = df[df['is_resolved']==1]
fig, ax = plt.subplots(figsize=(6,4))
ax.hist(closed['resolution_minutes'], bins=10, color='#6B3B8F', edgecolor='white')
ax.set_xlabel('Resolution time (minutes)')
ax.set_ylabel('Count')
ax.set_title('Distribution of Resolution Time (Closed Complaints)')
plt.tight_layout()
plt.savefig('outputs/fig4_resolution_time_hist.png', dpi=150)
plt.close()

#resolution rate by hour of day
hour_res = df.groupby('hour_of_day')['is_resolved'].mean()
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(hour_res.index, hour_res.values, marker='o', color='#8F3B3B')
ax.set_xlabel('Hour of day (created_date)')
ax.set_ylabel('Share resolved (Closed)')
ax.set_title('Resolution Rate by Hour of Day')
plt.tight_layout()
plt.savefig('outputs/fig5_resolution_by_hour.png', dpi=150)
plt.close()

print("Saved 5 EDA figures to outputs/")

#modeling
model_df = df.copy()

#preictors complaint_type_grp, agency, borough, hour_of_day, is_weekend, open_data_channel_type
X = pd.get_dummies(model_df[['complaint_type_grp', 'agency', 'borough',
                              'open_data_channel_type']], drop_first=True)
X['hour_of_day'] = model_df['hour_of_day']
X['is_weekend'] = model_df['is_weekend']
y = model_df['is_resolved']

scaler = StandardScaler()
X['hour_of_day'] = scaler.fit_transform(X[['hour_of_day']])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
try:
    auc = roc_auc_score(y_test, y_proba)
except ValueError:
    auc = float('nan')

print("\n=== Hold-out test performance ===")
print(f"Accuracy:  {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall:    {rec:.3f}")
print(f"F1:        {f1:.3f}")
print(f"ROC-AUC:   {auc:.3f}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=skf, scoring='accuracy')
cv_f1 = cross_val_score(clf, X, y, cv=skf, scoring='f1')
print("\n=== 5-fold cross-validation (accuracy) ===")
print(cv_scores, "mean:", cv_scores.mean())
print("=== 5-fold cross-validation (F1) ===")
print(cv_f1, "mean:", cv_f1.mean())

#baseline always predict majority class
baseline_acc = 1 - y.mean() if y.mean() < 0.5 else y.mean()
print(f"\nBaseline (majority-class) accuracy: {baseline_acc:.3f}")

#confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.5,4))
im = ax.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i,j], ha='center', va='center',
                color='white' if cm[i,j] > cm.max()/2 else 'black', fontsize=14)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Not Resolved','Resolved'])
ax.set_yticklabels(['Not Resolved','Resolved'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix (hold-out test set)')
plt.tight_layout()
plt.savefig('outputs/fig6_confusion_matrix.png', dpi=150)
plt.close()

#roc curve
fig, ax = plt.subplots(figsize=(5,4.5))
if not np.isnan(auc):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax.plot(fpr, tpr, color='#3B6E8F', label=f'ROC (AUC = {auc:.2f})')
ax.plot([0,1],[0,1],'--', color='gray', label='Chance')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve - Logistic Regression')
ax.legend()
plt.tight_layout()
plt.savefig('outputs/fig7_roc_curve.png', dpi=150)
plt.close()

#feature importance
coefs = pd.Series(clf.coef_[0], index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(7,6))
coefs.plot(kind='barh', ax=ax, color=['#8F3B3B' if v<0 else '#3B8F5E' for v in coefs.values])
ax.set_title('Logistic Regression Coefficients\n(positive = pushes toward "Resolved")')
ax.set_xlabel('Coefficient (standardized where applicable)')
plt.tight_layout()
plt.savefig('outputs/fig8_coefficients.png', dpi=150)
plt.close()

print("\nSaved model performance figures to outputs/")
print("\nTop coefficients:")
print(coefs)
