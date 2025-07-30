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
| <img src="image/update_design.png" height="300" alt="Prototype Library"><br>EMA ProtoUp. | <img src="image/match.png" height="300" alt="Matching Strategy"><br>MPMatch. | <img src="image/loss.png" height="300" alt="Matching Strategy"><br>ProtoSurv Loss. |

## 📝Requirements

Prepare the available PyTorch(>=2.5.1) environment and ：

```setup
pip install -r requirements.txt
```

## 🔥 Training

To train our model in the paper, run this command:

```train
python main.py
```

>📋 Before training, specify the data set and training configuration using the options_XX_XX.py file. <br>
>📋 Other experimental files can be found in the "experiments" folder.
