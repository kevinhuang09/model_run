import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import umap
import os
import seaborn as sns
import random as rd
from sklearn.preprocessing import StandardScaler

# ================================================
# 可視化類別
# ================================================
class Visualization:

    def __init__(self, dataFile, outputPrefix, outputDir,
                 colors=None, sizes=None, marker=None,
                 showPlot=False, scale_data=True):
        """
        showPlot: True -> plt.show() (顯示圖表)
                  False -> 不顯示，只儲存圖檔 (預設)
        scale_data: True -> 標準化數據
        """
        self.dataFile = dataFile
        self.outputName = outputPrefix
        self.outputPath = outputDir
        self.outputTsnePath = f'{outputDir}/tsne/'
        self.outputUmapPath = f'{outputDir}/umap/'
        self.showPlot = showPlot
        self.scale_data = scale_data

        # === 讀取資料 ===
        df = pd.read_csv(self.dataFile, index_col=[0])
        if 'y' not in df.columns:
            raise ValueError("CSV 必須包含欄位 'y' 作為類別標籤")

        y = df['y'].values
        unique_labels = np.sort(np.unique(y))
        num_classes = len(unique_labels)

        # === 顏色設定 ===
        if not colors:
            self.colors = sns.color_palette("hsv", num_classes)
        else:
            self.colors = colors
            if len(colors) < num_classes:
                extra = sns.color_palette("hsv", num_classes - len(colors))
                self.colors = list(self.colors) + list(extra)

        # === 點大小設定 ===
        if not sizes:
            self.sizes = [6 for _ in range(num_classes)]
        else:
            self.sizes = sizes
            if len(sizes) < num_classes:
                self.sizes = list(self.sizes) + [self.sizes[-1]] * (num_classes - len(sizes))

        # === 標記符號設定 ===
        default_markers = ['o', '^', 's', 'p', 'D', 'v', 'x', '+', '*', 'h', 'H']
        if not marker:
            self.marker = default_markers[:num_classes]
        else:
            self.marker = marker
            if len(marker) < num_classes:
                self.marker = list(self.marker) + [self.marker[-1]] * (num_classes - len(marker))

        # === 建立輸出資料夾 ===
        os.makedirs(self.outputPath, exist_ok=True)
        os.makedirs(self.outputTsnePath, exist_ok=True)
        os.makedirs(self.outputUmapPath, exist_ok=True)

    # =====================================================
    # 內部工具：讀取資料 + 標準化
    # =====================================================
    def _prepare_data(self):
        df = pd.read_csv(self.dataFile, index_col=[0])
        y = df['y'].values
        X = df.drop(["y"], axis=1).values
        if self.scale_data:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        return X, y

    # =====================================================
    # (1) PCA 降維視覺化
    # =====================================================
    def plotPca(self):
        X, y = self._prepare_data()
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(8, 6))
        unique_labels = np.sort(np.unique(y))
        for i, label in enumerate(unique_labels):
            mask = (y == label)
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       color=self.colors[i % len(self.colors)],
                       s=self.sizes[i % len(self.sizes)],
                       marker=self.marker[i % len(self.marker)],
                       label=f'Class {label}', alpha=0.8)
        ax.set_xlabel('PC1', fontsize=14)
        ax.set_ylabel('PC2', fontsize=14)
        ax.legend(fontsize=10)
        plt.title("PCA Visualization", fontsize=14)

        plt.savefig(f"{self.outputPath}/{self.outputName}_PCA.png", dpi=300, bbox_inches='tight')
        if self.showPlot:
            plt.show()
        plt.close()

    # =====================================================
    # (2) t-SNE 降維視覺化
    # =====================================================
    def plotTsne(self, perplexityList=[5, 10, 30, 50]):
        X, y = self._prepare_data()
        unique_labels = np.sort(np.unique(y))
        randomInt = np.random.randint(0, 10000)

        for perplexity in perplexityList:
            tsne = TSNE(n_components=2, perplexity=perplexity,
                        random_state=randomInt, init='pca')
            X_tsne = tsne.fit_transform(X)

            fig, ax = plt.subplots(figsize=(8, 6))
            for i, label in enumerate(unique_labels):
                mask = (y == label)
                ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                           color=self.colors[i % len(self.colors)],
                           s=self.sizes[i % len(self.sizes)],
                           marker=self.marker[i % len(self.marker)],
                           label=f'Class {label}', alpha=0.8)
            ax.set_xlabel('Dimension 1', fontsize=14)
            ax.set_ylabel('Dimension 2', fontsize=14)
            ax.legend(fontsize=10)
            plt.title(f"t-SNE (Perplexity={perplexity})", fontsize=14)

            plt.savefig(f"{self.outputTsnePath}/{self.outputName}_tSNE_p{perplexity}.png", dpi=300, bbox_inches='tight')
            if self.showPlot:
                plt.show()
            plt.close()

    # =====================================================
    # (3) UMAP 降維視覺化
    # =====================================================
    def runUmap(self, n_neighbors_list=[5, 10, 15], min_dist_list=[0.1, 0.25, 0.5]):
        X, y = self._prepare_data()
        unique_labels = np.sort(np.unique(y))

        for n_neighbors in n_neighbors_list:
            for min_dist in min_dist_list:
                reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                                    n_components=2, random_state=42)
                X_umap = reducer.fit_transform(X)

                fig, ax = plt.subplots(figsize=(8, 6))
                for i, label in enumerate(unique_labels):
                    mask = (y == label)
                    ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                               color=self.colors[i % len(self.colors)],
                               s=self.sizes[i % len(self.sizes)],
                               marker=self.marker[i % len(self.marker)],
                               label=f'Class {label}', alpha=0.8)
                ax.set_xlabel('Dimension 1', fontsize=14)
                ax.set_ylabel('Dimension 2', fontsize=14)
                ax.legend(fontsize=10)
                plt.title(f"UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})", fontsize=14)

                plt.savefig(f"{self.outputUmapPath}/{self.outputName}_UMAP_nn{n_neighbors}_dist{min_dist}.png", dpi=300, bbox_inches='tight')
                if self.showPlot:
                    plt.show()
                plt.close()


# =====================================================
# 主程式執行區
# =====================================================
if __name__ == "__main__":
    # 資料路徑設定
    dataPath = '../data/mlData/112_standard/40/'

    # 建立可視化物件（showPlot=False 不顯示圖，只儲存）
    visObj = Visualization(
        dataFile=dataPath + "indp_F40.csv",
        outputPrefix='TestVis',
        outputDir="./VisualizationOutput",
        colors=[], sizes=[8, 8, 8, 8], marker=['o', 'D', 'x', 'p'],
        showPlot=False,  # ✅ 不顯示視窗
        scale_data=True  # ✅ 標準化資料（建議開啟）
    )

    # 執行三種降維繪圖
    visObj.plotPca()
    visObj.plotTsne([5, 10, 30, 50])
    visObj.runUmap([5, 10, 15], [0.1, 0.25, 0.5])
