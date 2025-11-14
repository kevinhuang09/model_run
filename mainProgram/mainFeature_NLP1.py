import json, sys
import os
# 將 project_root 加入 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from userPackage.Package_Encode import EncodeAllFeatures
from userPackage.FeatureStat import FeatureStat
#  移到外面再把舊的加進空的dict裡面
ifeatureDict = {"AAC": True,
                "AAINDEX": False,  # 注意!!需等長
                "CKSAAGP": [True, 5],
                "CTDC": True,
                "CTDD": True,
                "CTDT": True,
                "CTriad": True,  # 會產生feature 343個
                "DDE": True,
                "DPC": True,
                "GAAC": True,
                "GDPC": True,
                "GTPC": True,
                "KSCTriad": [True, 0],  # 會產生feature 343個
                "QSOrder": [False, 30, 0.1],
                "TPC": False,  # 會有8000個feature 不建議開啟
                "SOCN": [False, 3],
                "APAAC": [True, 3, 0.05],
                "Geary": [True, 3],
                "Moran": [True, 3],
                "NMBroto": [True, 3],
                "CKSAAP": [True, 3],  # 會產生feature 1600個
                "BINARY": False,  # 注意!!需等長
                "PAAC": [True, 3, 0.05]
                }

PfeatureDict = {"DDOR": True,
                "RRI": True,
                "SER": True,
                "SEP": True,
                "SE": True,
                "QSO": [True, 3, 0.1]
                }  # gap=3 w=0.1

AMPfeatureDict = {"length": True,
                  "calculate_mw": [True, True],  # [0] = on(True)/off [1] = amide
                  "calculate_charge": [True, 7, True],  # [0] = on(True)/off [1] = ph, [2] = amide
                  "charge_density": [True, 7, True],  # [0] = on(True)/off [1] = ph, [2] = amide
                  "isoelectric_point": [True, True],  # [0] = on(True)/off [1] = amide
                  "instability_index": True,
                  "aromaticity": True,
                  "aliphatic_index": True,
                  "hydrophobic": True,
                  "aasi": True,
                  "abhprk": [True, 5],  # [0] = on(True)/off [1] = window
                  "argos": True,
                  "bulkiness": True,
                  "charge_phys": True,
                  "charge_acid": True,
                  "cougar": [True, 5],  # [0] = on(True)/off [1] = window
                  "ez": [True, 5],  # [0] = on(True)/off [1] = window
                  "flexibility": True,
                  "gravy": True,
                  "levitt_alpha": True,
                  "mss": True,
                  "msw": [True, 5],  # [0] = on(True)/off [1] = window
                  "pepArc": True,
                  "polarity": True,
                  "refractivity": True,
                  "tm_tend": True,
                  "z3": [True, 5],  # [0] = on(True)/off [1] = window
                  "z5": [True, 5],  # [0] = on(True)/off [1] = window
                  "formula": True,  # C,H,N,O,S atom composition
                  "boman_index": True,
                  "eisenberg": True,
                  "hopp_woods": True,
                  "janin": True,
                  "kytedoolittle": True
                  }

OVPfeatureDict = {"OVPC": True,
                  "OVP": [True, 4, 4]  # 兩個數為 N, C 端胺基酸數目  N= C=
                  }

MotifBitVecfeatureDict = {"Usage": False,
                          "motifList": ['FKK', 'LKL', 'KKLL', 'KWK', 'VLK',
                                        'CY'
                                        ''
                                        'CR', 'CRR', 'RFC', 'RRR', 'LKKL']
                          }

centerGDPDict = {"Usage": False, "UseGap": False, "gap_size": -1}  # 若是預測每個 amino acid 的 label 在使用

featureDict = {'iFeature': ifeatureDict,
               'pFeature': PfeatureDict,
               'ampFeature': AMPfeatureDict,
               'ovpFeature': OVPfeatureDict,
               'motifBitVecFeature': MotifBitVecfeatureDict,
               'centerGDPFeature': centerGDPDict}
# =====================================================================
# 路徑與參數
# =====================================================================
mlDataPath = "../data/mlData/"
paramPath = "../data/param/"
featureStatPath = '../data/featureStat/'

normalizeMethod = 'standard'   #robust minmax  standard
dataName = 'HemoPi_1'  # 資料名稱  social  mood

# =====================================================================
# 讀取 CSV
# =====================================================================
try:
    # 訓練集
    encodeTrainDf = pd.read_csv('../data/featureStat/first_10/data112_test.csv', index_col=0)

    encodeTrainDf = encodeTrainDf.rename(columns={'v34': 'y'})
    # 測試集
    encodeIndpDf1 = pd.read_csv('../data/featureStat/first_10/data112_train.csv', index_col=0)
    encodeIndpDf1 = encodeIndpDf1.rename(columns={'v34': 'y'})
    if 'y' not in encodeTrainDf.columns:
        raise KeyError("rename 失敗，請確認 CSV 是否真的有欄位 v34")
    else:
        print("✅ rename 成功，目標欄位已命名為 y。")
except FileNotFoundError as e:
    print(f"錯誤：找不到檔案，請檢查路徑。{e}")
    sys.exit()

encodeObj = EncodeAllFeatures()

encodeObj.dataEncodeSetup(saveFeatureDict=featureDict,  # normalization 前傳出來
                          saveJsonPath=paramPath + f'{dataName}_featureTypeDict.json',  # 把 featureDict 存至 json 檔
                          loadJsonPath=None,  # 讀取 featureDict 的 pkl 檔
                          b_loadJson=False)

# =====================================================================
# 強制特徵轉為數值
# =====================================================================
feature_cols = [col for col in encodeTrainDf.columns if col != 'y']
print("嘗試將所有特徵欄位強制轉換為數值...")
for df in [encodeTrainDf, encodeIndpDf1]:
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
print("完成：已將所有特徵轉換為數值 (NaN 將由 delNan 處理)。")

# =====================================================================
# delNan 與 normalization
# =====================================================================
delNanTrainDf = FeatureStat.delNan(data=encodeTrainDf, logPath='../data/featureStat/first_10/data112_test.csv')
delNanIndpDf = FeatureStat.delNan(data=encodeIndpDf1, logPath='../data/featureStat/first_10/data112_train.csv')

nmlzScalerPath = paramPath + f'{dataName}_{normalizeMethod}Scaler.pkl'

trainNmlzDf = encodeObj.dataNormalization(
    encodeTrainDf=delNanTrainDf,
    encodeIndpDf=None,
    normalization=normalizeMethod,
    saveNmlzScalerPklPath=nmlzScalerPath,
    loadNmlzScalerPklPath=None,
    b_loadPkl=False
)

indpNmlzDf1 = encodeObj.dataNormalization(
    encodeTrainDf=None,
    encodeIndpDf=delNanIndpDf,
    normalization=normalizeMethod,
    saveNmlzScalerPklPath=None,
    loadNmlzScalerPklPath=nmlzScalerPath,
    b_loadPkl=True
)

# =====================================================================
# Feature Stat
# =====================================================================
trainNmlzCsvPath = featureStatPath + f'train_{dataName}_{normalizeMethod}.csv'
featureAnalysisXlsxPath = featureStatPath + "featureAnalysis.xlsx"

trainNmlzDf.to_csv(trainNmlzCsvPath)

featureStatObj = FeatureStat(dataPath=trainNmlzCsvPath)
featureStatObj.sdAnalysis(saveFigPath=featureStatPath + f"sd_analysis_{dataName}_{normalizeMethod}.jpg")
featureStatObj.featureValuePct_analysis(saveFinalExcel=featureAnalysisXlsxPath)

# 移除低變異特徵
filteredTrainNmlzDf, removeList = featureStatObj.processData(
    xlsxPath=featureAnalysisXlsxPath,
    columnName='top1percent',
    number='+0.98',
    protectFeatSubstringList=[]
)
featureStatObj.processDataLog(logPath='../data/mlData/')

filterTrainNmlzPath = featureStatPath + f'filtered_train_{dataName}_{normalizeMethod}.csv'
removeFeatureListPath = featureStatPath + f'remove_feature_list_{dataName}_{normalizeMethod}.json'
filteredTrainNmlzDf.to_csv(filterTrainNmlzPath)
with open(removeFeatureListPath, 'w') as f:
    json.dump(removeList, f)

# =====================================================================
# 最終 dtype 檢查與修正
# =====================================================================
print("\n--- 最終 dtype 檢查與修正 ---")
X_cols = filteredTrainNmlzDf.columns.drop('y', errors='ignore')

for df_name, df in [("train", filteredTrainNmlzDf), ("indp", indpNmlzDf1)]:
    for col in X_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype(float).fillna(0.0)
    invalid_cols = df.select_dtypes(include=['object','category','string']).columns
    if len(invalid_cols) > 0:
        print(f"[警告] {df_name} 還有非數值欄位: {invalid_cols.tolist()}")
        sys.exit("數據類型轉換失敗，請檢查原始數據。")
    else:
        print(f"{df_name} 數據型別 OK，全為數值。")

# =====================================================================
# Boruta 特徵選擇與評估
# =====================================================================
print("\n--- 啟動 Boruta 特徵選擇 ---")
skipFeatureList = []
brtObj = encodeObj.dataBoruta(
    borutaMethod='XGB',
    runBoruta=True,
    featRankPath=mlDataPath,
    trainDf=filteredTrainNmlzDf,
    skipFeatureList=skipFeatureList
)

# encodeObj.dataEvalFeatureNum(
#     startNum=50, endNum=510, step=20,
#     featNumScorePath=mlDataPath,
#     saveCsvPath=mlDataPath,
#     trainDf=filteredTrainNmlzDf,
#     indpDf=indpNmlzDf1,
#     brtObj=brtObj,
#     foldNum=5,
#     session=None
# )

encodeObj.dataEvalFeatureNum(startNum=5, endNum=70, step=5,
                             featNumScorePath=mlDataPath, saveCsvPath=mlDataPath,
                             trainDf=filteredTrainNmlzDf, indpDf=indpNmlzDf1, brtObj=brtObj, foldNum=5, session = None)   #sessionID可修改成任意整數，ex:1,4,10,15...

# encodeObj.dataDecidedFeatureNum(featureNum=90, saveCsvPath=mlDataPath,
#                                 trainDf=filteredTrainNmlzDf, indpDf=indpNmlzDf1,
#                                 brtObj=brtObj)# 決定好 feature 數字請開這個