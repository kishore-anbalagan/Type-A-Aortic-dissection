# A Multi-Agent AI Framework for Type A Aortic Dissection

## 📌 Overview

This project is an AI-powered medical image segmentation and clinical decision-support system designed for **Type A Aortic Dissection (TAAD)**, a life-threatening cardiovascular condition affecting the aorta.

The system analyzes 3D CT Angiography (CTA) scans, segments the affected regions, extracts anatomical measurements, and generates structured medical reports using Large Language Models (LLMs).

It combines **Deep Learning, Explainable AI, and Multi-Agent AI** to assist healthcare professionals in medical image analysis and clinical decision-making.

## 🎯 Objectives

- Automatically segment Type A Aortic Dissection from 3D CTA scans.
- Compare different deep learning segmentation models.
- Extract quantitative anatomical measurements.
- Generate automated medical reports using LLMs.
- Provide AI-assisted clinical decision support.
- Reduce manual image analysis workload.

## ✨ Key Features

- **3D Medical Image Segmentation** — Segments affected regions using 3D U-Net.
- **Model Comparison** — Compares 3D U-Net, V-Net, and SegResNet.
- **Performance Evaluation** — Evaluates segmentation using Dice Score and IoU.
- **Anatomical Measurements** — Extracts volume, dimensions, centroid, and other spatial measurements.
- **Explainable AI** — Uses Grad-CAM to visualize regions influencing model predictions.
- **Automated Report Generation** — Generates structured medical reports using Llama 3.2.
- **Multi-Agent AI** — Coordinates specialized agents for medical image analysis.
- **Question Answering** — Allows users to ask questions about segmentation results and reports.

## 🏗️ System Architecture

          3D CTA Scan
               |
               v
       Image Preprocessing
               |
               v
      3D U-Net Segmentation
               |
               v
       Segmentation Mask
               |
               v
       Multi-Agent Controller
               |
       +-------+--------+
       |                |
  Evaluation       Measurement
    Agent              Agent
       |                |
       +-------+--------+
               |
               v
        LLM Report Agent
               |
               v
      Recommendation Agent
               |
               v
      AI-Assisted Clinical
        Decision Support


## 📂 Dataset

The project uses the **ImageTAAD (Task068_TAAD)** dataset, containing 3D CT Angiography scans and expert-annotated segmentation masks.

| Parameter - Description |

| Dataset - ImageTAAD |
| Imaging Modality - CT Angiography (CTA) |
| Archive Size - Approximately 28 GB |
| File Format - .nii.gz (NIfTI) |
| Image Type - 3D Medical Images |
| Input Dimensions - 128 × 128 × 128 |
| Annotation - Expert Segmentation Masks |

The dataset is preprocessed using NiBabel and MONAI before being passed to the segmentation models.

[ImageTAAD Dataset](https://zenodo.org/records/14950156)

## 🧠 Deep Learning Models

### 3D U-Net

The primary segmentation model uses an encoder-decoder architecture with skip connections to capture spatial relationships between CT slices and generate three-dimensional segmentation masks.

### V-Net

A volumetric convolutional neural network designed for 3D medical image segmentation.

### SegResNet

A residual neural network that uses residual connections to extract features and perform medical image segmentation.

- **Dice Score:** Measures the overlap between predicted and ground-truth segmentation masks.
- **IoU:** Measures the intersection of predicted and actual regions relative to their union.

## 🤖 Multi-Agent AI Framework

The system uses specialized AI agents coordinated through a centralized controller.

| Agent - Function |

| Controller Agent - Manages the overall workflow |
| Evaluation Agent - Calculates segmentation performance metrics |
| Measurement Agent - Extracts anatomical measurements |
| LLM Agent - Generates structured medical reports |
| Recommendation Agent - Provides AI-assisted clinical recommendations |
| Question Agent - Answers questions about analysis results |

## 🛠️ Technology Stack

| Category - Technology |

| Programming Language - Python |
| Deep Learning - PyTorch |
| Medical Image Processing - MONAI, NiBabel |
| Numerical Processing - NumPy |
| Segmentation - 3D U-Net, V-Net, SegResNet |
| Agent Orchestration - LangGraph |
| Large Language Model - Llama 3.2 |
| Explainable AI - Grad-CAM |
| Visualization - Matplotlib |
