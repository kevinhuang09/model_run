import pandas as pd
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog, messagebox

# === 1. 讓使用者多選 CSV 檔案 ===
root = tk.Tk()
root.withdraw()  # 不顯示主視窗

file_paths = filedialog.askopenfilenames(
    title="選擇要繪圖的 CSV 檔案（可多選）",
    filetypes=[("CSV files", "*.csv")]
)

if not file_paths:
    messagebox.showinfo("取消", "未選擇任何檔案。")
    exit()

# === 2. 建立輸出資料夾 ===
output_dir = "result_折線圖"
os.makedirs(output_dir, exist_ok=True)

# === 3. 逐一處理每個檔案 ===
for file_path in file_paths:
    try:
        # --- 解析檔名 ---
        base_name = os.path.basename(file_path)
        name_without_ext = os.path.splitext(base_name)[0]
        parts = name_without_ext.split("_")

        if len(parts) >= 3:
            year, normalize, form = parts[0], parts[1], parts[2].upper()
        else:
            messagebox.showwarning("跳過檔案", f"~檔名格式錯誤：{base_name}\n應為 年分_標準化方式_形式.csv")
            continue

        title_name = f"{year}_{normalize}_{form}"

        # --- 讀取 CSV ---
        df = pd.read_csv(file_path, encoding='utf-8-sig')

        if not {'MCC', 'Model'}.issubset(df.columns):
            messagebox.showwarning("跳過檔案", f"~檔案 {base_name} 缺少必要欄位 'MCC' 或 'Model'")
            continue

        # --- 取 X、Y ---
        x_values = df.iloc[:, 0]   # 第一欄為 X 軸（feature number）
        y_values = df['MCC']       # Y 軸為 MCC 值

        # --- 繪圖 ---
        plt.figure(figsize=(8, 4))
        plt.plot(x_values, y_values, color='#1f77b4', linewidth=3)
        plt.title(title_name, fontsize=16, weight='bold')
        plt.xlabel("feature number", fontsize=12)
        plt.ylabel("mcc score", fontsize=12)
        plt.grid(True, linestyle='-', alpha=0.3)
        plt.xlim(min(x_values), max(x_values))
        plt.ylim(y_values.min() - 0.05, y_values.max() + 0.05)  # 自動範圍並加一點緩衝
        plt.tight_layout()

        # --- 儲存圖檔 ---
        output_path = os.path.join(output_dir, f"{title_name}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✅ 已完成：{output_path}")

    except Exception as e:
        messagebox.showerror("錯誤", f"處理 {file_path} 時發生錯誤：\n{e}")

messagebox.showinfo("完成", f"✅ 所有折線圖已儲存到資料夾：\n{output_dir}")
