# Multimodal Feature Prototype Learning for Accurate and Interpretable Cancer Survival Prediction

## 💡Primary contributions

To overcome the challenges of interpretability in survival analysis, we propose **FeatProto**. This is a novel framework for **Feature Prototype Learning** in WSI-Genetic based survival prediction. Our key contributions are summarized as follows:
1) 🕐 The first design of the Feature Prototype Library with Wandering Prototypes.
2) 🕐 EMA ProtoUp: Exponential Moving Average Prototype update strategy.
3) 🕐 MPMatch: Multi-level Deep Prototype Matching Strategy.
4) 🕐 ProtoSurv Loss: Prototype-Survival Fusion Loss.

## 🧗 Compare with other survival prediction methods

<div align="center">
<img src="image/compare.png" width="60%">
</div>

Feature prototype learning with global-local fused features and multi-level deep prototype matching for interpretable survival prediction;

## 💡highlight

|  |  |  |
| :---: | :---: | :---: |
| <img src="image/update_design.png" height="200" alt="Prototype Library"><br>EMA ProtoUp. | <img src="image/match.png" height="200" alt="Matching Strategy"><br>MPMatch. | <img src="image/loss.png" height="200" alt="Matching Strategy"><br>ProtoSurv Loss. |

## 📃 Dataset
Download two public datasets from the following link:

[TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD)

[TCGA-BLCA](https://portal.gdc.cancer.gov/projects/TCGA-BLCA)

## 📃 Preprocess
The CLAM model was employed for fully automated data preprocessing.

<img width="240" height="163" alt="wsi" src="https://github.com/user-attachments/assets/5b2ec499-6e8c-4099-bf95-a4623653f2ed" />

<img width="505" height="163" alt="patch" src="https://github.com/user-attachments/assets/9d37f6eb-8c4b-46ff-b7f5-fb7a4ed2522b" />


## 📝Requirements

Prepare the available PyTorch(>=2.5.1) environment and ：

```setup
pip install -r requirements.txt
```


## 🔥 Training

To train and test our model in the paper, please run the following command:

```train
python main.py
```

>📋 Before training, specify the data set and training configuration using the options_XX_XX.py file. <br>
>📋 Other experimental files can be found in the "experiment" folder.
