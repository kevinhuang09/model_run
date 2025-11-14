import json
import pandas as pd
import sys
import os
# 將 project_root 加入 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from MLProcess.PycaretWrapper import PycaretWrapper
from MLProcess.Scoring import Scoring
from MLProcess.Predict import Predict
from MLProcess.DrawPlot import DrawPlot

# ============================================================
# ✅ 如果你只有 Excel/CSV 檔案（已經是特徵資料），
#    請直接在這裡設定檔案路徑
# ============================================================
mlDataPath = "../data/mlData/"
paramPath = "../data/param/"
finalModelPath = "../data/finalModel"
mlScorePath = "../data/mlScore/"
dataPath = '../data/mlData/109_standard/30/'
# C:\Users\tempadmin\Desktop\kevin\peptideML_run\peptideML_v2_0714\data\featureStat\first_10

dataFile = dataPath + "indp_F30.csv"   # 🔸改成你的資料檔案
print("dataPath read OK")
featureNum = 30
normalizeMethod = 'standard'
dataName = 'HemoPi_1'

# ============================================================
# ❌ 以下部分僅適用於有「胺基酸序列」需要特徵編碼時
# ============================================================
"""
from userPackage.Package_Encode import EncodeAllFeatures
from userPackage.LoadDataset import LoadDataset
from userPackage.Package_CheckData import CheckData

ldObj = LoadDataset(minSeqLength=5)
indpNegPath = '../data/HemoPI_1_neg_val20%.fasta'
indpPosPath = '../data/HemoPI_1_pos_val20%.fasta'
indpNegSeqDict = ldObj.readFasta(indpNegPath)
indpPosSeqDict = ldObj.readFasta(indpPosPath)
testDict = {0: indpNegSeqDict, 1: indpPosSeqDict, -1: None}

encodeObj = EncodeAllFeatures()
encodeObj.dataEncodeSetup(saveFeatureDict=None,
                          saveJsonPath=None,
                          loadJsonPath=paramPath + f'{dataName}_featureTypeDict.json',
                          b_loadJson=True)
encodeIndpDf = encodeObj.dataEncodeOutPut(dataDict=testDict)
indpNmlzDf = encodeObj.dataNormalization(encodeIndpDf=encodeIndpDf,
                                         normalization=normalizeMethod,
                                         loadNmlzScalerPklPath=paramPath + f'{dataName}_{normalizeMethod}Scaler.pkl',
                                         b_loadPkl=True)
removeFeatureListPath = f'../data/featureStat/remove_feature_list_{dataName}_{normalizeMethod}.json'
skipFeatureList = [s for s in indpNmlzDf.columns if s.__contains__("MotifBitVec")]
brtObj = encodeObj.dataBoruta(trainDf=None, runBoruta=False,
                              featRankPath=mlDataPath + 'Boruta-featureRank-XGB.csv',
                              skipFeatureList=skipFeatureList)
encodeObj.dataDecidedFeatureNum(featureNum=featureNum,
                                saveCsvPath=mlDataPath,
                                indpDf=indpNmlzDf,
                                brtObj=brtObj)
print("encoding feature done")
"""

# ============================================================
# ✅ 從這裡開始：直接載入你自己的 Excel/CSV 特徵資料
# ============================================================

# 你的 Excel 應該已經包含特徵 + 一欄 "y" 作為標籤
dataIndpDf = pd.read_csv(dataFile, index_col=0)

dataIndp_X = dataIndpDf.drop(["y"], axis=1)
dataIndp_y = dataIndpDf[["y"]]

# ============================================================
# 載入模型並進行預測
# ============================================================
modelNameList = [
    'lightgbm', 'rbfsvm', 'gbc', 'ridge', 'lr', 'lda', 'ada',
    'knn', 'nb', 'et', 'rf', 'xgboost', 'gpc', 'mlp', 'dt',
    'svm', 'qda', 'catboost'
]



pycObj = PycaretWrapper()
setupDf = pycObj.doSetup(needTrain=False)
finalModelList = pycObj.doLoadModel(path=finalModelPath,
                                    fileNameList=modelNameList,
                                    b_isFinalizedModel=True)

predObjIndp = Predict(dataX=dataIndp_X, modelList=finalModelList)
predVectorListIndp, probVectorListIndp = predObjIndp.doPredict()

predVectorDf = pd.DataFrame(predVectorListIndp, index=modelNameList, columns=dataIndpDf.index).T
probVectorDf = pd.DataFrame(probVectorListIndp, index=modelNameList, columns=dataIndpDf.index).T
predVectorDf.to_csv(mlScorePath + 'predVector.csv')
probVectorDf.to_csv(mlScorePath + 'probVector.csv')

# ============================================================
# 評分與繪圖
# ============================================================
def doScoring(predVectorListIndp, probVectorListIndp, dataIndp_y, modelNameList, finalModelList):
    scoreObjIndp = Scoring(predVectorList=predVectorListIndp,
                           probVectorList=probVectorListIndp,
                           answerDf=dataIndp_y,
                           modelNameList=modelNameList)
    bestPredVectorListIndp = scoreObjIndp.optimizeMcc(
        cutOffList=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        method='mcc',
        bestCutoffJsonPath=f'{paramPath}/bestCutoff1.json'
    )
    bestPredVectorListIndp = scoreObjIndp.loadCutoff(f'{paramPath}/bestCutoff1.json')
    scoreDfIndp = scoreObjIndp.doScoring(b_optimizedMcc=True,
                                         sortColumn='mcc',
                                         path=mlScorePath + 'singleModelScore.csv')

    drawObj = DrawPlot(answerDf=dataIndp_y,
                       modelList=finalModelList,
                       modelNameList=modelNameList,
                       predArrList=predVectorListIndp,
                       probArrList=probVectorListIndp)
    aucDf = drawObj.drawROC(colorList=None, title=False,
                            titleName='Receiver Operating Characteristic',
                            setDpi=True, legendSize=11, labelSize=20,
                            save=True, saveLoc=mlScorePath + 'singleModelIndeROC.png',
                            show=True, dpi=300, figSize=(12, 9), topNum=5)
    return scoreDfIndp


scoreDfIndp = doScoring(predVectorListIndp, probVectorListIndp, dataIndp_y, modelNameList, finalModelList)
print("Scoring done.")
