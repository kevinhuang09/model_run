import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import umap
import os
import seaborn as sns
import random as rd

# ================================================
# 可視化類別 (Visualization)
# ================================================
class Visualization:

    def __init__(self, dataFile, outputPrefix, outputDir, colors=[], sizes=[], marker=[]):
        """
        初始化設定：
        dataFile: 輸入的 CSV 檔案（需含 y 標籤欄位）
        outputPrefix: 輸出檔名前綴
        outputDir: 輸出資料夾路徑
        colors/sizes/marker: 各類別顏色、點大小、標記符號（可自動生成）
        """
        self.dataFile = dataFile
        self.outputName = outputPrefix
        self.outputPath = outputDir
        self.outputTsnePath = f'{outputDir}/tsne/'
        self.outputUmapPath = f'{outputDir}/umap/'

        # === 讀取資料 ===
        df = pd.read_csv(self.dataFile, index_col=[0])
        y = df['y']  # 這裡假設你的資料中有一欄 "y" 是類別標籤
        unique_labels = np.unique(y)
        num_classes = len(unique_labels)

        # === 顏色 ===
        if colors is None or len(colors) == 0:
            self.colors = sns.color_palette("hsv", num_classes)
        else:
            self.colors = colors

        # === 點大小 ===
        if sizes is None or len(sizes) == 0:
            self.sizes = [rd.randint(3, 6) for _ in range(num_classes)]
        else:
            self.sizes = sizes

        # === 標記符號 ===
        if marker is None or len(marker) == 0:
            self.marker = ['o', '^', 's', 'p', 'D', 'v', 'x', '+']
            if num_classes > len(self.marker):
                self.marker.extend(['*'] * (num_classes - len(self.marker)))
        else:
            self.marker = marker

        # === 建立輸出資料夾 ===
        os.makedirs(self.outputPath, exist_ok=True)
        os.makedirs(self.outputTsnePath, exist_ok=True)
        os.makedirs(self.outputUmapPath, exist_ok=True)

    # =====================================================
    # (1) 繪製 PCA 降維視覺化
    # =====================================================
    def plotPca(self):
        df = pd.read_csv(self.dataFile, index_col=[0])
        y = df['y']
        X = df.drop(["y"], axis=1)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(8, 6))
        unique_labels = np.unique(y)
        for i, label in enumerate(unique_labels):
            ax.scatter(X_pca[y == label, 0], X_pca[y == label, 1],
                       color=self.colors[i % len(self.colors)],
                       s=self.sizes[i % len(self.sizes)],
                       marker=self.marker[i % len(self.marker)],
                       label=f'Class {label}')
        ax.set_xlabel('PC1', fontsize=20)
        ax.set_ylabel('PC2', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)
        ax.legend(fontsize=14)
        plt.title("PCA Visualization", fontsize=16)

        plt.savefig(f"{self.outputPath}/{self.outputName}_PCA.png", dpi=300)
        # plt.show()

    # =====================================================
    # (2) 繪製 t-SNE 視覺化
    # =====================================================
    def plotTsne(self, perplexityList):
        df = pd.read_csv(self.dataFile, index_col=[0])
        y = df['y']
        X = df.drop(["y"], axis=1)
        unique_labels = np.unique(y)
        randomInt = np.random.randint(0, 100)

        for perplexity in perplexityList:
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=randomInt)
            X_tsne = tsne.fit_transform(X)

            fig, ax = plt.subplots(figsize=(8, 6))
            for i, label in enumerate(unique_labels):
                ax.scatter(X_tsne[y == label, 0], X_tsne[y == label, 1],
                           color=self.colors[i % len(self.colors)],
                           s=self.sizes[i % len(self.sizes)],
                           marker=self.marker[i % len(self.marker)],
                           label=f'Class {label}')
            ax.set_xlabel('Dimension 1', fontsize=20)
            ax.set_ylabel('Dimension 2', fontsize=20)
            ax.tick_params(axis='both', labelsize=18)
            ax.legend(fontsize=14)
            plt.title(f"t-SNE (Perplexity={perplexity})", fontsize=16)

            plt.savefig(f"{self.outputTsnePath}/{self.outputName}_tSNE_p{perplexity}.png", dpi=300)
            # plt.show()

    # =====================================================
    # (3) 執行 UMAP 降維 + 視覺化
    # =====================================================
    def runUmap(self, n_neighbors_list, min_dist_list):
        df = pd.read_csv(self.dataFile, index_col=[0])
        y = df['y']
        X = df.drop(["y"], axis=1)

        for n_neighbors in n_neighbors_list:
            for min_dist in min_dist_list:
                reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2)
                X_umap = reducer.fit_transform(X)

                fig, ax = plt.subplots(figsize=(8, 6))
                unique_labels = np.unique(y)
                for i, label in enumerate(unique_labels):
                    ax.scatter(X_umap[y == label, 0], X_umap[y == label, 1],
                               color=self.colors[i % len(self.colors)],
                               s=self.sizes[i % len(self.sizes)],
                               marker=self.marker[i % len(self.marker)],
                               label=f'Class {label}')
                ax.set_xlabel('Dimension 1', fontsize=20)
                ax.set_ylabel('Dimension 2', fontsize=20)
                ax.tick_params(axis='both', labelsize=18)
                ax.legend(fontsize=14)
                plt.title(f"UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})", fontsize=16)

                plt.savefig(f"{self.outputUmapPath}/{self.outputName}_UMAP_nn{n_neighbors}_dist{min_dist}.png", dpi=300)
                # plt.show()

# =====================================================
# 主程式執行區
# =====================================================
dataPath = '../data/mlData/112_standard_clustering0/20/'
visObj = Visualization(
    dataFile=dataPath + "indp_F20.csv",  # 你的 Excel 轉成 CSV 檔案
    outputPrefix='TestVis',
    outputDir="./VisualizationOutput",
    colors=[], sizes=[8, 8, 8, 8], marker=['o', 'D', 'x', 'p']
)

# PCA
visObj.plotPca()

# t-SNE
perplexityList = [5, 10, 30, 50]
visObj.plotTsne(perplexityList)

# UMAP
nNeighborsList = [5, 10, 15]
minDistList = [0.1, 0.25, 0.5]
visObj.runUmap(nNeighborsList, minDistList)
