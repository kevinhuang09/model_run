import pandas as pd
import numpy as np
import random
import sys
import os
# 將 project_root 加入 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from MLProcess.PycaretWrapper import PycaretWrapper
from MLProcess.Predict import Predict
from MLProcess.Scoring import Scoring
from MLProcess.Stacking import Stacking
from MLProcess.Voting import Voting
from MLProcess.DrawPlot import DrawPlot
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from collections import Counter

def changeBinaryFeatureInDf(dataDf):
    """
    因為 LightGBM 無法接受 binary feature 以及 int64 type 的 feature, 所以人工處理.
    binary feature: 隨機挑 1% 來改變數值 (加減 0.01 or 乘上 0.99/1.01)
    int64 type feature: 手動轉換為 float64 type
    :param dataDf:
    :return:
    """
    pd.options.mode.chained_assignment = None
    threshold = len(dataDf.index.tolist()) * (95 / 100)
    for column in dataDf.columns.to_list():
        dfUniqueValue = dataDf[column].unique()
        count_class = Counter(dataDf[column])
        dfCounterValue = pd.DataFrame.from_dict(count_class, orient='index', columns=["Count"])
        dfCounterValueSum = dfCounterValue['Count'].nlargest(2).sum()
        if (dfCounterValueSum >= threshold) and (column != 'y'):
            value1 = dfCounterValue['Count'].nlargest(2).index.tolist()[0]
            value2 = dfCounterValue['Count'].nlargest(2).index.tolist()[1]
            if 0 in dfUniqueValue:
                convertMaxValue = value1 - 0.01
                convertMinValue = value2 + 0.01
                print('Value of ' + str(column) + ' Converted')
                print(str(value1) + '  --+0.01-->  ' + str(convertMaxValue))
                print(str(value2) + '  --+0.01-->  ' + str(convertMinValue))
            else:
                convertMaxValue = value1 * 0.99
                convertMinValue = value2 * 1.01
                print('Value of ' + str(column) + ' Converted')
                print(str(value1) + '  --*0.99-->  ' + str(convertMaxValue))
                print(str(value2) + '  --*1.01-->  ' + str(convertMinValue))
            value1Index = list(dataDf.loc[dataDf[column] == value1].index[:])
            value2Index = list(dataDf.loc[dataDf[column] == value2].index[:])
            countMax_int = int(np.ceil(len(value1Index) * 0.1))
            countMin_int = int(np.ceil(len(value2Index) * 0.1))
            randomMaxIndex = random.sample(value1Index, countMax_int)
            randomMinIndex = random.sample(value2Index, countMin_int)
            dataDf[column].loc[randomMaxIndex] = dataDf[column].loc[randomMaxIndex].replace(value1, convertMaxValue)
            dataDf[column].loc[randomMinIndex] = dataDf[column].loc[randomMinIndex].replace(value2, convertMinValue)
        if (dataDf[column].dtype.name == 'int64') and (column != 'y'):
            dataDf[column] = dataDf[column].astype('float64')
            print('Type of ' + str(column) + ' Converted')
            print('int64  ---->  float64')

    return dataDf


def voting(dataIndp, loadModelPath, voteNumList, selfTestScoreDf, sortingMeasure):
    """
    多模型投票 (Voting)

    Parameters
    ----------
    dataIndp : pd.DataFrame
        含 y 欄位的獨立測試集
    loadModelPath : str
        模型存放路徑
    voteNumList : list
        每次投票選多少 top model，例如 [3,5,7]
    selfTestScoreDf : pd.DataFrame
        selfTestScore 結果，用於排序挑選 top model
    sortingMeasure : str
        根據哪個指標排序挑選 top model

    Returns
    -------
    scoreDf : pd.DataFrame
        投票 binary 預測結果評分
    scoreProbDf : pd.DataFrame
        投票 probability 預測結果評分
    """

    dataIndp_y = dataIndp[["y"]]
    pycVoteObj = PycaretWrapper()

    voteModelNameList = []
    voteBinaryList = []  # 儲存每個投票模型的 binary 預測
    voteProbList = []  # 儲存每個投票模型的 probability 預測

    # 依 sortingMeasure 排序，挑 top 模型
    selfTestScoreDf = selfTestScoreDf.sort_values(by=sortingMeasure, ascending=False)
    selfTestModelNameList = [''.join(idx) for idx in selfTestScoreDf.index.tolist()]

    for voteNum in voteNumList:
        topModelFiles = selfTestModelNameList[:voteNum]
        finalModelList = pycVoteObj.doLoadModel(loadModelPath, b_isFinalizedModel=True, fileNameList=topModelFiles)

        # 暫存單次投票預測結果
        tempBinaryPred = []
        tempProbPred = []

        for model in finalModelList:
            # 安全抓取特徵
            if hasattr(model, "feature_name_"):
                features = model.feature_name_
            else:
                features = dataIndp.drop("y", axis=1).columns.tolist()

            X_test_aligned = dataIndp[features]

            predObj = Predict(dataX=X_test_aligned, modelList=[model])
            predVectorList, probVectorList = predObj.doPredict()

            tempBinaryPred.append(predVectorList[0])
            tempProbPred.append(probVectorList[0])

        # 將多模型投票結果進行平均或加權
        voteBinaryList.append(np.round(np.mean(tempBinaryPred, axis=0)).astype(int))
        voteProbList.append(np.mean(tempProbPred, axis=0))
        voteModelNameList.append(f'voting_{voteNum}')

    # 計算 binary 投票分數
    scoreObjBinary = Scoring(predVectorList=voteBinaryList,
                             probVectorList=voteProbList,
                             answerDf=dataIndp_y,
                             modelNameList=voteModelNameList)
    scoreDf = scoreObjBinary.doScoring(b_optimizedMcc=False, sortColumn='mcc')

    # 計算 probability 投票分數
    scoreObjProb = Scoring(predVectorList=voteBinaryList,
                           probVectorList=voteProbList,
                           answerDf=dataIndp_y,
                           modelNameList=voteModelNameList)
    scoreProbDf = scoreObjProb.doScoring(b_optimizedMcc=False, sortColumn='mcc')

    return scoreDf, scoreProbDf


#def pepProAna

#####################################################################
#   '''確定feature數目後做tunedModel & CV用的'''                       #
#####################################################################


if __name__ == "__main__":
    # 你的程式流程
    mlDataPath = "../data/mlData/"  # 內含 feature selection 後的 data 檔案 ex : train_F390.csv, boruta 檔案 ex :Boruta-featRank-RF.csv
    paramPath = "../data/param/"  # 內含檔案: featureTypeDict.pkl, normalize.pkl
    finalModelPath = "../data/finalModel"  # train 好且 finalize 的 model 內含檔案 ex: lr_final.pkl
    tuneModelPath = "../data/tuneModel"  # tune 好，但未進行finalize 的 model 內含檔案 ex: lr_tuned.pkl
    mlScorePath = "../data/mlScore/"  # 內含 ml model 預測完並算好分的檔案 ex: cvScore.csv, singleModelScore_Indp.csv
    # ratioPath = "../data/PeptideProperty/"
    # ratioPicPath = "../data/PeptidePropertyPic/"
    print("path set OK")
    print("debug")
    train_cols = set(pd.read_csv("../data/mlData/109_standard/30/indp_F30.csv", index_col=[0]).columns)
    indp_cols = set(pd.read_csv("../data/mlData/109_standard/30/train_F30.csv", index_col=[0]).columns)
    print("✅ Train columns count:", len(train_cols))
    print("✅ Indp columns count:", len(indp_cols))
    print("🧩 Missing in indp:", set(train_cols) - set(indp_cols))
    print("🧩 Extra in indp:", set(indp_cols) - set(train_cols))
    # print(len(train_cols))
    # print(len(indp_cols))

    # for i in range(1, 11):
        # np.random.seed(i)
        # random.seed(i)
        # print(f"Current seed = {i}")

    i = 1
    featNumber = 30
    
    modelNameList = ['lightgbm', 'catboost', 'rbfsvm', 'gbc', 'ridge', 'lr', 'lda', 'ada', 'knn', 'nb', 'et', 'rf',
    'xgboost', 'gpc', 'mlp', 'dt', 'svm', 'qda']

    dataTrainDf = pd.read_csv("../data/mlData/109_standard/30/train_F30.csv",
                              index_col=[0])  # 例如檔名為train_F190.csv
    print(dataTrainDf.shape[0])
    dataTrainDf = changeBinaryFeatureInDf(dataTrainDf)
    pycObj = PycaretWrapper()
    setupDf = pycObj.doSetup(trainData=dataTrainDf)
    # 一般情況建議使用 TPE search
    pycObj.doTuneModel(searchLibrary='optuna', searchAlg='tpe', includeModelList=modelNameList, foldNum=5,
                       n_iter=10, early_stopping=False, customGridDict=None)

        # 以grid search 做 tune model (通常使用於RBFSVM)
        # CList = [2**-5, 2**-3, 2**-1, 2**1, 2**3, 2**5, 2**7, 2**9, 2**11, 2**13, 2**15]
        # gammaList = [2**-15, 2**-13, 2**-11, 2**-9, 2**-7, 2**-5, 2**-3, 2**-1, 2**1, 2**3]
        # customGridDict = {'rbfsvm': {'C': CList, 'gamma': gammaList}}
        # pycObj.doTuneModel(searchLibrary='scikit-learn', searchAlg='grid', includeModelList=['rbfsvm'], foldNum=5,
        #                    n_iter=100, early_stopping=False', customGridDict=customGridDict)

    pycObj.doSaveModel(tuneModelPath, b_isFinalizedModel=False)  # 儲存tune好的model
    tunedModelList = pycObj.doLoadModel(tuneModelPath, fileNameList=modelNameList,
                                                b_isFinalizedModel=False)  # 讀取tune好的model
        # import time
        # import os
        # import random
        # 用 os.urandom 產生高品質隨機種子
        # seed = int.from_bytes(os.urandom(4), "little") % 1000000


    tunedModelParamList, scoreRank = pycObj.doCompareModel(
        fold=10,
        includeModelList=tunedModelList
    )

    scoreRank.to_csv(mlScorePath + f'cvScore{i}.csv')
    print("The ten iterative is complete write to mlscore")
    #####################################################################
    #     拿FinalizeModel做independent test                              #
    #####################################################################

    dataIndp = pd.read_csv(mlDataPath + "109_standard/" + "30/indp_F30" + ".csv",
                           index_col=[0])  # 例如檔名為Indp_F190.csv   ##加上test1/2
    # dataIndp = changeBinaryFeatureInDf(dataIndp)
    print("read test file successfully")

    dataIndp_X = dataIndp.drop(["y"], axis=1)
    dataIndp_y = dataIndp[["y"]]
    pycObj.doFinalizeModel()
    pycObj.doSaveModel(finalModelPath, b_isFinalizedModel=True)
    finalModelList = pycObj.doLoadModel(path=finalModelPath, fileNameList=modelNameList, b_isFinalizedModel=True)
    print("load module successfully")

    # ✅ 對齊特徵
    dataIndp_X = dataIndp.drop(["y"], axis=1)
    # dataIndp_X = dataIndp.drop(["y"], axis=1)
    print(f"Independent test data aligned: {dataIndp_X.shape}")
    #
    # # 取模型實際使用的特徵（避免 shape mismatch）
    # final_model = finalModelList[0]  # 這裡假設只用一個模型
    # if hasattr(final_model, "feature_name_"):
    #     trained_features = final_model.feature_name_
    #     print(f"✅ Model trained with {len(trained_features)} features: {trained_features}")
    # else:
    #     # 如果是 pipeline 物件，可抓 pipeline 欄位
    #     try:
    #         trained_features = final_model.named_steps["preprocessor"].transformers_[0][2]
    #         print(f"✅ Model trained with {len(trained_features)} features (from pipeline).")
    #     except:
    #         trained_features = dataIndp_X.columns.tolist()  # fallback
    #         print("⚠️ 無法自動取得模型特徵，使用所有欄位 fallback")

    # 對齊測試集欄位
    # dataIndp_X = dataIndp[trained_features]


    predObjIndp = Predict(dataX=dataIndp_X, modelList=finalModelList)
    predVectorListIndp, probVectorListIndp = predObjIndp.doPredict()  # predVectorListIndp：model 產生的原始 0 or 1 預測結果, probVectorListIndp：model 產生的原始 probability 預測結果
    # predVectorDf = pd.DataFrame(predVectorListIndp, pepName=modelNameList, columns=dataIndp.pepName).T
    probVectorDf = pd.DataFrame(probVectorListIndp, index=modelNameList, columns=dataIndp.index).T
    # predVectorDf.to_csv(mlScorePath + 'predVector.csv')
    probVectorDf.to_csv(mlScorePath + f'probVector{i}.csv')
    print("predict score is already store")
    scoreObjIndp = Scoring(predVectorList=predVectorListIndp, probVectorList=probVectorListIndp,
                           answerDf=dataIndp_y, modelNameList=modelNameList)
    bestPredVectorListIndp = scoreObjIndp.optimizeMcc(cutOffList=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # bestPredVectorListIndp：probVectorListIndp 經過最佳 cutoff 轉出的 0 or 1 vector (binary prediction)
                                                      method='mcc',
                                                      bestCutoffJsonPath=f'{paramPath}/bestCutoff{i}.json')
    bestPredVectorDf = pd.DataFrame(bestPredVectorListIndp, index=modelNameList, columns=dataIndp.index).T

    bestPredVectorDf.to_csv(f'../data/predResultDf{i}.csv')

    scoreDfIndp = scoreObjIndp.doScoring(b_optimizedMcc=True, path=mlScorePath + f'singleModelScore_Indp{i}.csv',
                                         sortColumn='mcc')
    print("Indp score is already store")
    #plotPredConfidence
    scoreObjIndp.plotPredConfidence(predictionsList=probVectorListIndp, trueLabelsDf=dataIndp_y, numBins=10,
                                    modelNameList=modelNameList,
                                    outputExcel=mlScorePath + f"plotPredConfidence{i}.xlsx",
                                    figSave=True,
                                    figSavePath=mlScorePath)
    drawObj = DrawPlot(answerDf=dataIndp_y, modelList=finalModelList, modelNameList=modelNameList,
                       predArrList=predVectorListIndp, probArrList=probVectorListIndp)
    aucDf = drawObj.drawROC(colorList=None, title=False, titleName='Receiver Operating Characteristic', setDpi=True,
                            legendSize=11, labelSize=20, save=True, saveLoc=mlScorePath + 'Multi_Single_Model.png',
                            show=True,
                            dpi=300, figSize=(12, 9))

    #####################################################################
    #           voting & stacking                                       #
    #####################################################################

    clusterNumList = [3, 5, 7, 9, 11]  # [2, 3]
    
    modelNameList = ['lightgbm', 'rbfsvm', 'gbc', 'ridge', 'lr', 'catboost', 'lda', 'ada', 'knn', 'nb', 'et',  'rf',
    'xgboost', 'gpc', 'mlp', 'dt', 'svm', 'qda']
    stackObj = Stacking(loadModelPath=tuneModelPath,
                        modelNameList=modelNameList,
                        trainDataPath=mlDataPath + '109_standard/' + f'/{featNumber}/' + "train_F" + str(featNumber) + ".csv",
                        testDataPath=mlDataPath + '109_standard/' + f'/{featNumber}/' + "indp_F" + str(featNumber) + ".csv",
                        clusterNumList=clusterNumList)
    selfTestScoreDf = stackObj.genSelfTestResult(drawPlot=True)
    selfTestScoreDf.to_csv(mlScorePath + f'selfTestScore{i}.csv')
    # stkModelList = stackObj.genStkModel(selfTestScoreLabel='auc', final_estimator=LogisticRegression(), drawPlot=True,
    #                                     metric='euclidean', linkageType='ward')
    # 只有當模型數量 > 1 才做 stacking
    if len(selfTestScoreDf) > 1:
        stkModelList = stackObj.genStkModel(selfTestScoreLabel='auc', final_estimator=LogisticRegression(),
                                            drawPlot=True,
                                            metric='euclidean', linkageType='ward')
        stkScoreDf = stackObj.stkModelPredictScoring(scoreCsvPath=mlScorePath + 'stkModelScore.csv',
                                                     drawPlot=True,
                                                     b_isBinary=True)
    else:
        print("Only one model available, skipping stacking")
        stkModelList = []
        stkScoreDf = pd.DataFrame()  # 空的 DataFrame 做為 fallback

    voteNumList = [3, 5, 7, 9, 11]
    scoreVoteDfIndp, scoreVoteProbDfIndp = voting(dataIndp=dataIndp,
                                                  loadModelPath=finalModelPath,
                                                  voteNumList=voteNumList,
                                                  selfTestScoreDf=selfTestScoreDf,
                                                  sortingMeasure='mcc')

    scoreVoteDfIndp.to_csv(mlScorePath + f'VoteScorePred{i}.csv')
    scoreVoteProbDfIndp.to_csv(mlScorePath + f'VoteScoreProb{i}.csv')

    print(f"complete {i} times iterations")
