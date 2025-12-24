import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA

#######################################################################################################################

pd.set_option('display.max_columns', 7)
pd.set_option('display.max_rows', 7)

#######################################################################################################################

df = pd.read_csv('codon_usage.csv', low_memory=False)

print("\n",df.head())
print("\n",df.info())

df_uuu_numeric = pd.to_numeric(df['UUU'], errors='coerce')
non_float_uuu = df[df_uuu_numeric.isnull()]
df = df.drop(non_float_uuu.index).reset_index(drop=True)

df_uuc_numeric = pd.to_numeric(df['UUC'], errors='coerce')
non_float_uuc = df[df_uuc_numeric.isnull()]
df = df.drop(non_float_uuc.index).reset_index(drop=True)

df['UUU'] = pd.to_numeric(df['UUU'])
df['UUC'] = pd.to_numeric(df['UUC'])

print("\n",df.info())

print("\nNull value count:",df.isnull().values.any())

print("Duplicated value count: ",df.duplicated().any())

df = df.drop(columns=['DNAtype','SpeciesID','Ncodons','SpeciesName'])

#Barplot of target value counts
df['Kingdom'].value_counts().plot(kind='bar')
plt.xticks(rotation=45, ha='right')
plt.show()

#Correlation map of codons
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=False, cmap='coolwarm')
plt.show()

#######################################################################################################################

x=df.drop(columns=['Kingdom'], axis=1)
y=df['Kingdom']

#Centered log-ratio transformation ---> CLR = log(x/gmean(x))
def clr_transform(x_input, eps=1e-12):
    x_input = np.asarray(x_input, dtype=float)          #Changing input to nparray
    x_input = np.where(x_input <= 0, eps, x_input)      #Changing 0 or negative inputs to epsilon because of log(0)
    logX = np.log(x_input)
    gm = logX.mean(axis=1, keepdims=True)               #Log of geometric mean
    return logX - gm                                    #CLR transformation

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42, stratify=y)
x_train_raw = x_train
x_test_raw = x_test
x_train_clr = pd.DataFrame(clr_transform(x_train), columns=x_train.columns, index=x_train.index)
x_test_clr  = pd.DataFrame(clr_transform(x_test), columns=x_test.columns, index=x_test.index)

#######################################################################################################################

crv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = [
    ("Logistic Regression", LogisticRegression(class_weight='balanced',max_iter=15000)),
    ("SVC", SVC(class_weight='balanced', kernel='rbf')),
    ("Naive Bayes", GaussianNB()),
    ("Random Forest", RandomForestClassifier(class_weight='balanced', n_estimators=100, max_features='sqrt',
                                             random_state=42)),
    ("Gradient Boosting Classifier", GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_leaf_nodes=31,
                                                                subsample=0.8, random_state=42)),
]

model_results = []

for model_name, model in models:
    print("\n"f"Training {model_name}:")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    acc_scr = accuracy_score(y_test, y_pred)
    pre_scr = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rcl_scr = recall_score(y_test, y_pred, average='weighted')
    f1_scr = f1_score(y_test, y_pred, average='weighted')
    crv_scr = cross_val_score(model, x, y, cv=crv, scoring='f1_weighted')

    print("Accuracy: ", acc_scr)
    print("Precision: ", pre_scr)
    print("Recall: ", rcl_scr)
    print("F1: ", f1_scr)
    print("Mean F1: ", crv_scr.mean())

    model_results.append({
        "Model": model_name,
        "Accuracy": acc_scr,
        "Precision": pre_scr,
        "Recall": rcl_scr,
        "F1": f1_scr,
        "Mean F1": crv_scr.mean()
    })

results_df = pd.DataFrame(model_results)
results_df = results_df.sort_values(by='Mean F1', ascending=False)
print("\n", results_df)

best_model = results_df.iloc[0]['Model']
print("\nBest model: ", best_model)

#######################################################################################################################

#Mean F1 barplot
plt.figure(figsize=(10,5))
sns.barplot(data=results_df, x='Model', y='Mean F1', hue='Model', palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Classifier')
plt.tight_layout()
plt.show()

#Precision-Recall barplot
precision_recall_df = results_df.melt(
    id_vars='Model',
    value_vars=['Precision', 'Recall'],
    var_name='Metric',
    value_name='Score'
)
plt.figure(figsize=(12,6))
sns.barplot(data=precision_recall_df, x='Model', y='Score', hue='Metric')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Score')
plt.xlabel('Classifier')
plt.legend(title='Metric')
plt.tight_layout()
plt.show()

#All metrics barplot
metrics_long = results_df.melt(
    id_vars='Model',
    value_vars=['Accuracy', 'Precision', 'Recall', 'F1', 'Mean F1'],
    var_name='Metric',
    value_name='Score'
)
plt.figure(figsize=(12,6))
sns.barplot(data=metrics_long, x='Model', y='Score', hue='Metric')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Score')
plt.xlabel('Classifier')
plt.legend(title='Metric')
plt.tight_layout()
plt.show()

#######################################################################################################################

best_est = dict(models)[best_model]

if best_model in ['Logistic Regression', 'SVC']:
    best_estimator = Pipeline([('scaler', StandardScaler()),('classifier', best_est)])
    p = 'classifier__'
else:
    best_estimator = best_est
    p = ''

if best_model == 'Logistic Regression':
    param_grid_raw = {
        f'{p}C': [0.01, 0.1, 1, 10, 100],
        f'{p}max_iter': [15000],
        f'{p}class_weight': ['balanced']
    }
    param_grid_clr = param_grid_raw.copy()
elif best_model == 'SVC':
    param_grid_raw = {
        f'{p}C': [1, 10, 100, 1000, 10000],
        f'{p}gamma': ['scale', 0.1, 0.01, 0.001],
        f'{p}kernel': ['rbf'],
        f'{p}class_weight': ['balanced']
    }
    param_grid_clr = param_grid_raw.copy()
elif best_model == 'Naive Bayes':
    param_grid_raw = {
        'var_smoothing': [1e-9, 1e-8, 1e-7]
    }
    param_grid_clr = param_grid_raw.copy()
elif best_model == 'Random Forest':
    param_grid_raw = {
        'n_estimators': [100, 200, 400],
        'max_features': ['sqrt', 'log2'],
        'max_depth': [None, 20, 40],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'class_weight': ['balanced']
    }
    param_grid_clr = param_grid_raw.copy()
elif best_model == 'Gradient Boosting Classifier':
    param_grid_raw = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_leaf_nodes': [15, 31, 63],
        'subsample': [0.8, 1.0]
    }
    param_grid_clr = param_grid_raw.copy()
else:
    raise ValueError("Couldn't choose parameters!")

grid_raw = GridSearchCV(best_estimator, param_grid_raw, scoring='f1_weighted', cv=crv, refit = True, verbose = 2)
grid_raw.fit(x_train_raw, y_train)
raw_f1 = grid_raw.best_score_
print("\nRaw best F1:", raw_f1)
print("Raw best params:", grid_raw.best_params_)

grid_clr = GridSearchCV(best_estimator, param_grid_clr, scoring='f1_weighted', cv=crv, refit = True, verbose = 2)
grid_clr.fit(x_train_clr, y_train)
clr_f1 = grid_clr.best_score_
print("\nCLR best F1:", clr_f1)
print("CLR best params:", grid_clr.best_params_)

if clr_f1 > raw_f1:
    final_model = grid_clr.best_estimator_
    x_test_final = x_test_clr
    print("\nFINAL MODEL: CLR version selected")
else:
    final_model = grid_raw.best_estimator_
    x_test_final = x_test_raw
    print("\nFINAL MODEL: Raw version selected")

final_pred = final_model.predict(x_test_final)


print("\nFINAL TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, final_pred))
print("Weighted F1:", f1_score(y_test, final_pred, average='weighted', zero_division=0))
print(classification_report(y_test, final_pred, zero_division=0))

######################################################################################################################

#Final model confusion matrix
cm = confusion_matrix(y_test, final_pred)

plt.figure(figsize=(8,6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=final_model.classes_)
disp.plot(cmap='Blues', values_format='d')
plt.show()

#Final model classification report metrics
report = classification_report(y_test, final_pred, output_dict=True, zero_division=0)

report_df = pd.DataFrame(report).T
report_df = report_df.iloc[:-3, :3]

plt.figure(figsize=(12,6))
report_df.plot(kind='bar')
plt.ylabel('Score')
plt.ylim(0,1)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

#Mean Codon Usage by Kingdom
mean_raw = (pd.concat([x_train_raw, y_train], axis=1).groupby('Kingdom').mean())
mean_clr = (pd.concat([x_train_clr, y_train], axis=1).groupby('Kingdom').mean())

fig, axes = plt.subplots(1, 2, figsize=(14,5))

sns.heatmap(mean_raw, cmap='coolwarm', ax=axes[0])
axes[0].set_title('RAW')

sns.heatmap(mean_clr, cmap='coolwarm', center=0, ax=axes[1])
axes[1].set_title('CLR')

plt.tight_layout()
plt.show()

#PCA
fig, axes = plt.subplots(1, 2, figsize=(12,5))

pca_raw = PCA(n_components=2).fit_transform(x_train_raw)
pca_clr = PCA(n_components=2).fit_transform(x_train_clr)

sns.scatterplot(x=pca_raw[:,0], y=pca_raw[:,1], hue=y_train, ax=axes[0], alpha=0.7)
axes[0].set_title('RAW')

sns.scatterplot(x=pca_clr[:,0], y=pca_clr[:,1], hue=y_train, ax=axes[1], alpha=0.7)
axes[1].set_title('CLR')

plt.tight_layout()
plt.show()

