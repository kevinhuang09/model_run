import time
import os
import numpy as np
import random

for i in range(1, 11):
    # 用 os.urandom 產生高品質隨機種子
    seed = int.from_bytes(os.urandom(4), "little") % 1000000
    np.random.seed(seed)
    random.seed(seed)
    print(f"Current seed = {seed}")

    # tunedModelParamList, scoreRank = pycObj.doCompareModel(
    #     fold=5,
    #     includeModelList=tunedModelList
    # )
    #
    # scoreRank.to_csv(mlScorePath + f'cvScore{i}.csv')