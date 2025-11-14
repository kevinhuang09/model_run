import pandas as pd

filename = "data112"

# 讀取 Excel 檔
file_path = f'113.csv'
df = pd.read_csv(file_path)

# 查看前幾筆資料
print(df.head())

# 假設 v34 是標籤欄位，我們先依 v34 分成 0 / 1
df_0 = df[df['v34'] == 0]
df_1 = df[df['v34'] == 1]

# 固定抽樣筆數
train_0 = df_0.sample(n=200, random_state=786)
train_1 = df_1.sample(n=200, random_state=786)

# 從剩下的資料抽 test
remaining_0 = df_0.drop(train_0.index)
remaining_1 = df_1.drop(train_1.index)

test_0 = remaining_0.sample(n=50, random_state=786)
test_1 = remaining_1.sample(n=50, random_state=786)

# 合併 0 / 1 的 train/test
train = pd.concat([train_0, train_1], ignore_index=True)
test = pd.concat([test_0, test_1], ignore_index=True)

# 儲存成新的 Excel
train.to_csv(f'{filename}_train.csv', index=True)
test.to_csv(f'{filename}_test.csv', index=True)

print("✅ 已成功將 Excel 分割為固定筆數的 train.xlsx 與 test.xlsx")
