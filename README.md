# A Multi-Agent AI Framework for Segmentation and Decision Support in Type A Aortic Dissection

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
  

## **📂 Dataset**

The project uses the **ImageTAAD (Task068_TAAD)** dataset, which contains 3D CT Angiography scans and expert-annotated segmentation masks for Type-A Aortic Dissection analysis.

- **Dataset Name** — ImageTAAD (Task068_TAAD).
- **Imaging Modality** — Computed Tomography Angiography (CTA).
- **Dataset Size** — Approximately 28 GB (compressed archive).
- **File Format** — NIfTI (`.nii.gz`).
- **Image Type** — 3D volumetric medical images.
- **Input Dimensions** — Resized to 128 × 128 × 128 during preprocessing.
- **Annotation** — Expert-annotated segmentation masks.
- **Preprocessing** — Uses NiBabel and MONAI for image loading, resizing, normalization, and transformation.
- **Dataset Purpose** — Training and evaluating medical image segmentation models for Type-A Aortic Dissection.
- **Dataset Source** — [Download ImageTAAD Dataset](https://www.kaggle.com/datasets/xiaoweixumedicalai/imagetaad).

## **🧠 Deep Learning Models**

The system implements and compares three deep learning architectures for 3D medical image segmentation to identify affected regions in CT Angiography scans.

- **3D U-Net** — The primary segmentation model uses an encoder-decoder architecture with skip connections to extract spatial features and generate accurate 3D segmentation masks.
- **V-Net** — A volumetric convolutional neural network specifically designed for three-dimensional medical image segmentation.
- **SegResNet** — A residual-based neural network that uses residual connections to improve feature extraction and segmentation performance.
- **Model Comparison** — Compares all three architectures using Dice Score and Intersection over Union (IoU).
- **Best Performing Model** — 3D U-Net achieved the highest segmentation performance in the experimental evaluation.

## **📊 Evaluation Metrics**
- **Dice Score:** Measures the overlap between predicted and ground-truth segmentation masks.
- **IoU:** Measures the intersection of predicted and actual regions relative to their union.

## **🤖 Multi-Agent AI Framework**

The system uses specialized AI agents coordinated through a centralized controller using LangGraph to automate medical image analysis and report generation.

- **Controller Agent** — Manages and coordinates the overall workflow.
- **Evaluation Agent** — Calculates segmentation performance using Dice Score and IoU.
- **Measurement Agent** — Extracts anatomical measurements such as volume, dimensions, and centroid.
- **LLM Agent** — Generates structured medical reports using Llama 3.2.
- **Recommendation Agent** — Provides AI-assisted clinical recommendations for professional review.
- **Question Agent** — Answers user questions about segmentation results, anatomical measurements, and generated reports.

## **🛠️ Technology Stack**

- **Programming Language** — Python.
- **Deep Learning Framework** — PyTorch.
- **Medical Image Processing** — MONAI and NiBabel.
- **Numerical Processing** — NumPy.
- **Segmentation Models** — 3D U-Net, V-Net, and SegResNet.
- **Agent Orchestration** — LangGraph.
- **Large Language Model (LLM)** — Llama 3.2.
- **Explainable AI (XAI)** — Grad-CAM.
- **Visualization** — Matplotlib.
- **Performance Evaluation** — Dice Score and Intersection over Union (IoU).
