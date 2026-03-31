# 🤖 Smart Desktop AI — Advanced OS Agent (v4)

[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)](https://github.com/SwaranPaul/smart-desktop-ai)
[![License: ISC](https://img.shields.io/badge/License-ISC-blue.svg?style=for-the-badge)](https://opensource.org/licenses/ISC)
[![Repo](https://img.shields.io/badge/Repository-GitHub-lightgrey?style=for-the-badge)](https://github.com/SwaranPaul/smart-desktop-ai.git)

**Smart Desktop AI** is a state-of-the-art, high-performance desktop assistant designed for seamless screen understanding and direct interaction with your OS. Unlike traditional LLMs, it "sees" your screen via a sophisticated vision pipeline and interacts with your applications using direct mouse and keyboard control, all while operating locally for maximum privacy and low latency.

---

## ✨ Features

- **🚀 3-Tier Architecture**: Built with a decoupled design for maximum scalability and reliability:
    - **Frontend**: A modern, interactive React interface for real-time control.
    - **Backend Bridge**: A robust Node.js API bridge for efficient state management.
    - **Python AI Engine**: A high-performance core handling vision, logic, and execution.
- **👁️ AI Screen Vision**: 
    - **Contextual Vision**: Powered by `llava-phi3` via Ollama for deep screen understanding.
    - **Ground-Truth OCR**: Integrated Tesseract OCR for precise text extraction from the active window.
- **⌨️ Interactive Auto-Type**: Intelligent code suggestions that can be typed directly into your editor with semantic awareness (Ctrl+Alt+Space).
- **🛡️ Safety First**: A dedicated **Validation Engine** checks every AI-proposed action against safety protocols before execution.
- **🧵 Stateful Logic**: Uses a Context Manager to track history and maintain progress across multi-step tasks.
- **⚡ Low VRAM Optimization**: Optimized to run smoothly on machines with as little as **4GB VRAM**.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([User Interacts]) --> GUI[React Frontend - Port 5173]
    GUI <--> API[Node.js Backend - Port 3000]
    API <--> Py[Python AI Engine - Port 8000]
    
    subgraph "Python Core"
        Py --> Vision[Vision Engine: Ollama + Tesseract]
        Py --> Logic[Logic Agent: LLM Decision Tree]
        Py --> Validate[Safety Validator]
        Validate --> Exec[Action Executor: PyAutoGUI]
    end
    
    Vision -.-> Screen[(Active Window)]
    Exec -.-> Screen
```

---

## 🛠️ Prerequisites

| Component | Requirement | Note |
| :--- | :--- | :--- |
| **Python** | 3.10+ | Required for the AI Engine |
| **Node.js** | 18+ | Required for UI and API Bridge |
| **Ollama** | Latest | Must have `llava-phi3` and logic models pulled |
| **Tesseract** | 5.0+ | Required for ground-truth text extraction |

> [!IMPORTANT]
> **Tesseract Path**: Ensure the path to your Tesseract executable is correctly set in `config.py` (Current: `F:\tesseract\tesseract.exe`).

---

## 🚦 Installation & Setup Guide

To get the entire **Smart Desktop AI** system running, follow these steps:

### 1. Clone the Repository
```bash
git clone https://github.com/SwaranPaul/smart-desktop-ai.git
cd smart-desktop-ai
```

### 2. Python AI Engine Setup
The engine handles the core vision and logic capabilities.
```bash
# Install dependencies
pip install -r requirements.txt

# Start the engine (FastAPI)
python server.py
# OR run the stateful main loop:
python main.py
```

### 3. Node.js Backend Bridge Setup
This serves as the communication layer between the UI and the Python engine.
```bash
cd backend
npm install
node server.js
```

### 4. React Frontend Setup
The graphical dashboard for monitoring and control.
```bash
cd frontend
npm install
npm run dev
```

---

## 🚀 Quick Launch (Windows)
If you are on Windows, you can launch all three components at once using the provided PowerShell script:
```powershell
./start_all.ps1
```

---

## ⌨️ Using the Agent

1. **Activate**: Press `Ctrl + Alt + Space` to toggle the floating overlay.
2. **Set a Goal**: Type your objective (e.g., "Fix the indentation in this code") in the goal input.
3. **Analyze**: Click **Analyze** to see the OCR and vision layout notes.
4. **Explain**: Get a natural-language breakdown and code suggestions.
5. **Continue**: Launch the full agentic loop (Capture → Logic → Validate → Execute).
6. **Auto-Type**: Select and insert code suggestions directly at your cursor.

---

## 🧪 Training Pipeline & Datasets

The project includes a specialized training module for fine-tuning vision models locally.

### 📚 Datasets Used

| Dataset | Purpose | Source |
| :--- | :--- | :--- |
| **Custom Desktop** | Private OS-specific screenshots for UI element recognition. | Local `./screenshots` |
| **ICDAR 2015** | Robust scene text detection in high-resolution images. | Standard Benchmark |
| **COCO-Text** | Large-scale natural scene text and illegible text handling. | Microsoft COCO |
| **RVL-CDIP** | Document classification (16 categories: Letter, Form, Report, etc.). | Scanned Documents |
| **FUNSD** | Spatial layout and semantic entity labeling for form understanding. | Scanned Forms |

### 🛠️ Pipeline Features
- **Multi-Scale Training**: Uses EfficientNet-B0 backbone for high efficiency.
- **Task Weighting**: `desktop_text` is weighted 1.5x higher to prioritize your OS environment.
- **Mixed Precision**: Uses `torch.cuda.amp` to reduce memory footprint.
- **ONNX Export**: Models are exported to ONNX for fast inference in the main engine.

---

<p align="center">Built with ❤️ by the Smart Desktop AI Team</p>
