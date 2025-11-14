import pandas as pd

# Excel 檔案
file1 = 'file1.xlsx'
file2 = 'file2.xlsx'

# 自訂 sheet 名稱對應規則
# key = 原本名稱, value = 統一名稱
sheet_mapping = {
    'Ada Boost Classifier': 'ada',
    'MLP Classifier': 'mlp',
    'Decision Tree Classifier': 'dt',
    'Logistic Regression': 'lr',
    'SVM - Radial Kernel': 'rbfsvm',
    'Random Forest Classifier': 'rf',
    'CatBoost Classifier': 'catboost',
    'Quadratic Discriminant Analysis': 'qda',
    'Linear Discriminant Analysis': 'lda',
    'Light Gradient Boosting Machine': 'lightgbm',
    'Naive Bayes': 'nb',
    'Gradient Boosting Classifier': 'gbc',
    'Extra Trees Classifier': 'et',
    'Gaussian Process Classifier': 'gpc',
    'Ridge Classifier': 'ridge',
    'K Neighbors Classifier': 'knn',
    'knn': 'knn',
    'Extreme Gradient Boosting': 'xgboost',
    'SVM - Linear Kernel': 'svm'
}


# 讀取 Excel
xls1 = pd.read_excel(file1, sheet_name=None)
xls2 = pd.read_excel(file2, sheet_name=None)


# 先將 sheet 名稱映射到統一名稱
def map_sheet_names(xls, mapping):
    mapped = {}
    for sheet_name, df in xls.items():
        new_name = mapping.get(sheet_name, sheet_name)  # 沒有規則就保持原名
        mapped[new_name] = df
    return mapped


xls1_mapped = map_sheet_names(xls1, sheet_mapping)
xls2_mapped = map_sheet_names(xls2, sheet_mapping)

# 找出所有 sheet
all_sheets = set(xls1_mapped.keys()).union(set(xls2_mapped.keys()))
merged_sheets = {}

for sheet in all_sheets:
    df1 = xls1_mapped.get(sheet, pd.DataFrame())
    df2 = xls2_mapped.get(sheet, pd.DataFrame())

    if not df1.empty or not df2.empty:
        # 合併欄位不同的情況，自動補 NaN
        merged_sheets[sheet] = pd.concat([df1, df2], ignore_index=True, sort=False)

# 寫入新的 Excel
with pd.ExcelWriter('merged.xlsx') as writer:
    for sheet_name, df in merged_sheets.items():
        df.to_excel(writer, sheet_name=sheet_name, index=False)

print("完成合併！")
