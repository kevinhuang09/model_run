import pandas as pd

# 建立一個空的 dict，用來收集每個 module 的分數
module_scores = {}

# 逐一讀取 10 個 csv 檔
for i in range(1, 11):
    df = pd.read_csv(f'singleModelScore_Indp{i}.csv')
    # 假設 csv 檔有欄位 module 和 mcc
    for _, row in df.iterrows():
        module = row['Model']
        mcc = row['mcc']
        # 把每個 module 的分數放入 list
        if module not in module_scores:
            module_scores[module] = []
        module_scores[module].append(mcc)

# 建立一個 ExcelWriter
with pd.ExcelWriter('file2.xlsx', engine='openpyxl') as writer:
    for module, scores in module_scores.items():
        # 建立 DataFrame，顯示每次 cvscore 的結果
        df_module = pd.DataFrame({
            'singleModelScore': [f'singleModelScore_Indp{i}' for i in range(1, len(scores) + 1)],
            'MCC': scores
        })
        # 寫入該 module 的分頁
        df_module.to_excel(writer, sheet_name=module, index=False)

print("✅ 已產生 module_mcc_summary.xlsx ，每個 module 一個分頁。")
