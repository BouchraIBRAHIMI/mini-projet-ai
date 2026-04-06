"""
Application d'analyse de données RH - Script principal ML
Auteur: IBRAHIMI BOUCHRA
Module: Intelligence Artificielle & Machine Learning
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, confusion_matrix)
import json, os, pickle, warnings
warnings.filterwarnings('ignore')

# ─── 1. GÉNÉRATION DU DATASET RH SIMULÉ ─────────────────
np.random.seed(42)
n = 800

departments = ['Finance', 'IT', 'RH', 'Marketing', 'Opérations']
education   = ['Bac', 'Bac+2', 'Bac+3', 'Bac+5']
voyages     = ['Jamais', 'Rarement', 'Souvent']

age  = np.random.randint(22, 60, n)
anc  = np.random.randint(0, 30, n)
sal  = np.random.randint(3000, 15000, n)
proj = np.random.randint(1, 20, n)
hs   = np.random.randint(0, 40, n)
sat  = np.random.randint(1, 5, n)
satE = np.random.randint(1, 5, n)
perf = np.random.randint(1, 5, n)
form = np.random.randint(0, 6, n)
dept = np.random.choice(departments, n)
edu  = np.random.choice(education, n)
voy  = np.random.choice(voyages, n)

risk = (
    (age < 30).astype(int) * 2
  + (anc < 3).astype(int)  * 2
  + (sal < 5000).astype(int) * 2
  + (hs > 25).astype(int)  * 2
  + (sat < 2).astype(int)  * 3
  + (satE < 2).astype(int) * 2
  + (voy == 'Souvent').astype(int) * 2
  + np.random.randint(0, 4, n)
)
depart = (risk >= np.percentile(risk, 75)).astype(int)

df = pd.DataFrame({
    'Age': age, 'Ancienneté': anc, 'Salaire': sal,
    'NbProjetsMenés': proj, 'HeuresSupplémentaires': hs,
    'SatisfactionTravail': sat, 'SatisfactionEnviron': satE,
    'NotePerformance': perf, 'NbFormations': form,
    'Département': dept, 'NiveauÉducation': edu,
    'VoyagesAffaires': voy, 'Départ': depart
})

# ─── 2. PRÉTRAITEMENT ─────────────────────────────────────
print(f"Lignes: {len(df)} | Manquantes: {df.isnull().sum().sum()} | Doublons: {df.duplicated().sum()}")
print(f"Taux attrition: {df['Départ'].mean()*100:.1f}%")

le_dept = LabelEncoder(); le_edu = LabelEncoder(); le_voy = LabelEncoder()
df_enc = df.copy()
df_enc['Département']    = le_dept.fit_transform(df_enc['Département'])
df_enc['NiveauÉducation'] = le_edu.fit_transform(df_enc['NiveauÉducation'])
df_enc['VoyagesAffaires'] = le_voy.fit_transform(df_enc['VoyagesAffaires'])

# ─── 3. VISUALISATIONS ────────────────────────────────────
CHART_DIR = "charts"; os.makedirs(CHART_DIR, exist_ok=True)
BLUE="#1565C0"; RED="#C62828"; GREEN="#2E7D32"; ORANGE="#E65100"; PURPLE="#6A1B9A"; BG="#F8F9FA"
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'font.family':'DejaVu Sans'})

def save(name): plt.tight_layout(); plt.savefig(f"{CHART_DIR}/{name}.png", dpi=150, bbox_inches='tight', facecolor=BG); plt.close()

fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df['Age'], bins=18, color=BLUE, edgecolor='white'); ax.set_title("Distribution de l'Âge", fontsize=14, fontweight='bold'); ax.set_xlabel("Âge"); ax.set_ylabel("Effectif"); ax.grid(axis='y',alpha=0.25,linestyle='--'); save("hist_age")

fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df['Salaire'], bins=18, color=GREEN, edgecolor='white'); ax.set_title("Distribution des Salaires (MAD)", fontsize=14, fontweight='bold'); ax.set_xlabel("Salaire (MAD)"); ax.set_ylabel("Effectif"); ax.grid(axis='y',alpha=0.25,linestyle='--'); save("hist_salaire")

fig, ax = plt.subplots(figsize=(8,5))
colors_s = [RED if d==1 else BLUE for d in df['Départ']]
ax.scatter(df['Age'], df['Salaire'], c=colors_s, alpha=0.5, s=25, edgecolors='none')
ax.legend(handles=[mpatches.Patch(color=BLUE,label='Resté'),mpatches.Patch(color=RED,label='Parti')])
ax.set_title("Âge vs Salaire (attrition)", fontsize=14, fontweight='bold'); ax.set_xlabel("Âge"); ax.set_ylabel("Salaire (MAD)"); ax.grid(alpha=0.2,linestyle='--'); save("scatter_age_salaire")

fig, ax = plt.subplots(figsize=(7,4))
bp = ax.boxplot([df[df['Départ']==0]['SatisfactionTravail'],df[df['Départ']==1]['SatisfactionTravail']], labels=['Resté','Parti'], patch_artist=True)
bp['boxes'][0].set_facecolor(BLUE+'77'); bp['boxes'][1].set_facecolor(RED+'77')
for m in bp['medians']: m.set_color('#212121'); m.set_linewidth(2)
ax.set_title("Satisfaction vs Attrition", fontsize=14, fontweight='bold'); ax.set_ylabel("Score satisfaction (1–4)"); ax.grid(axis='y',alpha=0.25,linestyle='--'); save("boxplot_satisfaction")

depart_rate = df.groupby('Département')['Départ'].mean().sort_values(ascending=False)*100
fig, ax = plt.subplots(figsize=(8,4))
bars = ax.bar(depart_rate.index, depart_rate.values, color=[RED,ORANGE,BLUE,GREEN,PURPLE], edgecolor='white')
[ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold') for b, v in zip(bars, depart_rate.values)]
ax.set_title("Taux d'Attrition par Département", fontsize=14, fontweight='bold'); ax.set_ylabel("%"); ax.grid(axis='y',alpha=0.25,linestyle='--'); ax.set_ylim(0,max(depart_rate.values)*1.2); save("bar_attrition_dept")

numeric_cols = ['Age','Ancienneté','Salaire','NbProjetsMenés','HeuresSupplémentaires','SatisfactionTravail','SatisfactionEnviron','NotePerformance','NbFormations','Départ']
labels_s     = ['Âge','Ancien.','Salaire','Projets','HS','Satisf.','Environ.','Perf.','Form.','Départ']
corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(9,7))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(labels_s))); ax.set_yticks(range(len(labels_s)))
ax.set_xticklabels(labels_s, rotation=45, ha='right', fontsize=8); ax.set_yticklabels(labels_s, fontsize=8)
[ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if abs(corr.iloc[i,j])>0.5 else '#212121') for i in range(len(labels_s)) for j in range(len(labels_s))]
plt.colorbar(im, ax=ax, fraction=0.04); ax.set_title("Matrice de Corrélation", fontsize=14, fontweight='bold'); save("correlation_matrix")

print("Graphiques générés.")

# ─── 4. MODÈLE ML ─────────────────────────────────────────
features = ['Age','Ancienneté','Salaire','NbProjetsMenés','HeuresSupplémentaires',
            'SatisfactionTravail','SatisfactionEnviron','NotePerformance','NbFormations',
            'Département','NiveauÉducation','VoyagesAffaires']
X = df_enc[features]; y = df_enc['Départ']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
cm   = confusion_matrix(y_test, y_pred)
print(f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}")

fig, ax = plt.subplots(figsize=(5,4))
im2 = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Prédit: Resté','Prédit: Parti'],fontsize=10); ax.set_yticklabels(['Réel: Resté','Réel: Parti'],fontsize=10)
[ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,fontweight='bold',color='white' if cm[i,j]>cm.max()//2 else '#212121') for i in range(2) for j in range(2)]
ax.set_title("Matrice de Confusion",fontsize=13,fontweight='bold'); plt.colorbar(im2,ax=ax); save("confusion_matrix")

importances = model.feature_importances_
fi_df = pd.DataFrame({'Feature':features,'Importance':importances}).sort_values('Importance',ascending=True)
fig, ax = plt.subplots(figsize=(8,5))
bar_c = [RED if f in ['SatisfactionTravail','HeuresSupplémentaires','SatisfactionEnviron'] else BLUE for f in fi_df['Feature']]
ax.barh(fi_df['Feature'], fi_df['Importance'], color=bar_c, edgecolor='white')
ax.set_title("Importance des Variables (Random Forest)",fontsize=13,fontweight='bold'); ax.set_xlabel("Importance"); ax.grid(axis='x',alpha=0.25,linestyle='--'); save("feature_importance")

# ─── 5. EXPORT JSON ───────────────────────────────────────
os.makedirs("static", exist_ok=True)
results = {
    "accuracy": round(float(acc),4), "precision": round(float(prec),4), "recall": round(float(rec),4),
    "total_employees": int(n), "attrition_rate": round(float(df['Départ'].mean()*100),1),
    "avg_salary": round(float(df['Salaire'].mean()),0), "avg_age": round(float(df['Age'].mean()),1),
    "avg_satisfaction": round(float(df['SatisfactionTravail'].mean()),2),
    "avg_anciennete": round(float(df['Ancienneté'].mean()),1), "cm": cm.tolist(),
}
encoders_map = {"departements":list(le_dept.classes_), "educations":list(le_edu.classes_), "voyages":list(le_voy.classes_)}
with open("static/results.json","w",encoding="utf-8") as f: json.dump(results,f,ensure_ascii=False,indent=2)
with open("static/encoders.json","w",encoding="utf-8") as f: json.dump(encoders_map,f,ensure_ascii=False,indent=2)

os.makedirs("models", exist_ok=True)
with open("models/rf_model.pkl","wb") as f: pickle.dump(model,f)
with open("models/encoders.pkl","wb") as f: pickle.dump({'dept':le_dept,'edu':le_edu,'voy':le_voy},f)

# ─── 6. EXPORT DATASET CSV ────────────────────────────────
df.to_csv("static/dataset.csv", index=False, encoding="utf-8-sig")
print(f"Dataset exporté : static/dataset.csv ({len(df)} lignes)")

print("Tout exporté. Script terminé.")
