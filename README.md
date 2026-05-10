# AI Clinical Decision Support System (AI-CDS)

> A real-time, multi-agent AI platform that assists doctors at the point of care — combining medical imaging, NLP, and tabular analysis into a unified clinical decision engine.

---

## Project Overview

The **AI Clinical Decision Support System** is an end-to-end healthcare AI platform where a doctor uploads patient data (EHR notes, lab results, medical images) and receives a ranked differential diagnosis with treatment recommendations — in real time.

### Core Idea

| Input | Process | Output |
|---|---|---|
| Medical images (X-ray, MRI, CT) | PyTorch vision models (ViT, ResNet) | Ranked differential diagnosis |
| Clinical notes & EHR text | PyTorch NLP models (BioBERT) | Explained findings per modality |
| Lab results & vitals | TensorFlow tabular models (DNN) | Treatment plan with citations |
| All modalities combined | LangChain synthesis agent | Streamed to doctor dashboard |

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| API Gateway | FastAPI + Uvicorn | Async endpoints, SSE streaming |
| Orchestration | LangGraph | Multi-agent state machine |
| Agents | LangChain + RAG | Specialist reasoning per modality |
| Vision AI | PyTorch (ViT, ResNet) | X-ray / MRI / pathology analysis |
| NLP AI | PyTorch (BioBERT, ClinicalBERT) | EHR text, clinical note parsing |
| Tabular AI | TensorFlow (DNN, XGBoost) | Labs, vitals, risk scores |
| Vector DB | Chroma / Pinecone | Patient case & knowledge retrieval |
| Database | PostgreSQL + Redis | EHR storage + response caching |
| Frontend | React / Next.js | Doctor dashboard with SSE stream |

---

## System Architecture

```
Doctor / Clinician Portal
        │
        ▼
┌─────────────────────────────────────┐
│         FastAPI Gateway             │
│  Auth · Routing · Async · SSE       │
└─────────────────┬───────────────────┘
                  │
                  ▼
┌─────────────────────────────────────┐
│       LangGraph State Machine       │
│  Routes agents · Manages state ·   │
│  Handles retries · Parallel calls  │
└──────┬──────────┬──────────┬────────┘
       │          │          │
       ▼          ▼          ▼
┌──────────┐ ┌─────────┐ ┌──────────┐
│ Imaging  │ │   EHR   │ │   Lab    │
│  Agent   │ │  Agent  │ │  Agent   │
│(LangChain│ │(LangChai│ │(LangChai │
│  + RAG)  │ │  n+RAG) │ │  n+RAG)  │
└────┬─────┘ └────┬────┘ └────┬─────┘
     │             │           │
     ▼             ▼           ▼
┌──────────┐ ┌─────────┐ ┌──────────┐
│ PyTorch  │ │PyTorch  │ │TensorFlow│
│ Vision   │ │  NLP    │ │ Tabular  │
│CNN / ViT │ │BioBERT  │ │DNN / XGB │
└────┬─────┘ └────┬────┘ └────┬─────┘
     │             │           │
     └─────────────┴───────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│     LangChain Synthesis Agent       │
│  Merges findings → Diagnosis +      │
│  Treatment Plan with citations      │
└─────────────────┬───────────────────┘
                  │
                  ▼
     Doctor Dashboard (SSE Stream)
```

---

## Component Breakdown

### 1. FastAPI Gateway

Serves as the async API backbone for the entire system.

**Key responsibilities:**
- JWT-based doctor authentication
- Multipart file uploads (images, PDFs, CSVs)
- Async request routing to LangGraph
- Server-Sent Events (SSE) for real-time streaming of results
- Rate limiting and audit logging (HIPAA compliance)

```python
# Example: SSE streaming endpoint
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.graph import StateGraph

app = FastAPI()

@app.post("/analyze")
async def analyze_patient(patient_data: PatientInput):
    async def stream_results():
        async for event in cds_graph.astream(patient_data):
            yield f"data: {event.json()}\n\n"
    return StreamingResponse(stream_results(), media_type="text/event-stream")
```

---

### 2. LangGraph State Machine

Orchestrates the multi-agent workflow as a directed state graph.

**Key responsibilities:**
- Routes patient data to the correct specialist agents
- Runs imaging, EHR, and lab agents in parallel where possible
- Accumulates state across the multi-step reasoning pipeline
- Handles agent failures and retries gracefully
- Decides when enough evidence exists to synthesize

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class ClinicalState(TypedDict):
    patient_data: dict
    imaging_findings: str
    ehr_findings: str
    lab_findings: str
    final_diagnosis: str

graph = StateGraph(ClinicalState)
graph.add_node("imaging_agent", run_imaging_agent)
graph.add_node("ehr_agent", run_ehr_agent)
graph.add_node("lab_agent", run_lab_agent)
graph.add_node("synthesis_agent", run_synthesis_agent)

graph.add_edge("imaging_agent", "synthesis_agent")
graph.add_edge("ehr_agent", "synthesis_agent")
graph.add_edge("lab_agent", "synthesis_agent")
graph.add_edge("synthesis_agent", END)
```

---

### 3. LangChain Specialist Agents

Three domain-specific agents, each with its own prompt, tools, and RAG pipeline.

#### Imaging Agent
- Receives image embeddings from the PyTorch vision model
- Uses RAG over a radiology knowledge base (e.g., radiopaedia, MIMIC-CXR reports)
- Returns structured findings: detected pathologies + confidence scores

#### EHR Agent
- Parses extracted entities from BioBERT (diagnoses, medications, allergies)
- Retrieves similar past cases from the vector database
- Summarizes patient history relevant to current symptoms

#### Lab Agent
- Receives structured predictions from the TensorFlow tabular model
- Cross-references abnormal values against clinical reference ranges
- Flags critical values and computes composite risk scores (e.g., SOFA, qSOFA)

#### Synthesis Agent
- Chains all three agents' outputs using a clinical reasoning prompt
- Produces a ranked differential diagnosis (DDx) with supporting evidence
- Suggests treatment options and follow-up investigations

---

### 4. PyTorch Models

#### Vision Model — Medical Imaging
```python
import torch
import torchvision.models as models

class ChestXRayClassifier(torch.nn.Module):
    def __init__(self, num_classes=14):  # 14 CheXNet pathologies
        super().__init__()
        self.backbone = models.densenet121(pretrained=True)
        self.classifier = torch.nn.Linear(1024, num_classes)

    def forward(self, x):
        features = self.backbone.features(x)
        out = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        out = torch.flatten(out, 1)
        return torch.sigmoid(self.classifier(out))
```

**Training datasets:** CheXNet (NIH Chest X-ray14), MIMIC-CXR, VinDr-CXR

#### NLP Model — Clinical Text
- Fine-tuned **BioBERT** / **ClinicalBERT** on MIMIC-III notes
- Tasks: Named Entity Recognition (NER), relation extraction, ICD-10 code prediction
- Embeddings stored in Chroma/Pinecone for patient case retrieval

---

### 5. TensorFlow Models

#### Tabular Model — Lab Results & Vitals
```python
import tensorflow as tf

def build_lab_risk_model(input_dim: int, num_classes: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model
```

**Training datasets:** MIMIC-IV (structured EHR), eICU Collaborative Research Database

---

## Project Structure

```
ai-cds/
├── api/
│   ├── main.py                  # FastAPI app entry point
│   ├── routes/
│   │   ├── analyze.py           # /analyze endpoint (SSE)
│   │   ├── upload.py            # /upload (images, PDFs, CSVs)
│   │   └── auth.py              # JWT auth routes
│   └── middleware/
│       ├── audit_log.py         # HIPAA audit trail
│       └── rate_limiter.py
│
├── graph/
│   ├── state.py                 # ClinicalState TypedDict
│   ├── workflow.py              # LangGraph StateGraph definition
│   └── nodes/
│       ├── imaging_agent.py
│       ├── ehr_agent.py
│       ├── lab_agent.py
│       └── synthesis_agent.py
│
├── models/
│   ├── pytorch/
│   │   ├── vision/
│   │   │   ├── chest_xray.py    # DenseNet / ViT classifier
│   │   │   └── segmentation.py  # U-Net for organ segmentation
│   │   └── nlp/
│   │       ├── biobert_ner.py   # Named entity recognition
│   │       └── embeddings.py    # Sentence embeddings for RAG
│   └── tensorflow/
│       ├── lab_risk.py          # Lab result risk scoring DNN
│       └── vitals_lstm.py       # Time-series vitals (LSTM)
│
├── rag/
│   ├── vectorstore.py           # Chroma / Pinecone setup
│   ├── radiology_kb.py          # Radiology knowledge base ingestion
│   └── case_retriever.py        # Similar patient case retrieval
│
├── data/
│   ├── preprocessing/
│   │   ├── dicom_loader.py      # DICOM image handling
│   │   ├── ehr_parser.py        # HL7 / FHIR parsing
│   │   └── lab_normalizer.py    # Lab value standardization
│   └── schemas/
│       ├── patient.py           # Pydantic patient model
│       └── findings.py          # Findings output schema
│
├── tests/
│   ├── test_api.py
│   ├── test_agents.py
│   └── test_models.py
│
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Key Features

- **Real-time streaming** — Results stream to the doctor's dashboard as each agent completes, using FastAPI SSE (no waiting for full batch)
- **Multi-modal fusion** — Combines vision, NLP, and tabular signals into a single ranked diagnosis
- **Explainability** — Every finding is cited with the source (image region, EHR sentence, lab value)
- **HIPAA-ready** — Audit logging, JWT auth, and de-identification pipeline built in
- **Retrieval-augmented** — Agents retrieve from a clinical knowledge base and similar past cases
- **Modular** — Each agent and model can be updated or replaced independently

---

## Datasets

| Dataset | Modality | Use |
|---|---|---|
| MIMIC-CXR | Chest X-rays + reports | Vision model training + RAG |
| CheXNet (NIH X-ray14) | Chest X-rays | 14-pathology classifier |
| MIMIC-III / MIMIC-IV | EHR notes + structured labs | NLP + tabular models |
| eICU CRD | ICU vitals time-series | LSTM vitals model |
| VinDr-Mammo | Mammography | Breast cancer detection |
| PadChest | Chest X-rays (multilingual) | Transfer learning |

---

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/yourorg/ai-cds.git
cd ai-cds

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your keys (OpenAI, Pinecone, DB credentials)

# Start all services
docker-compose up -d

# Run the API server
uvicorn api.main:app --reload --port 8000
```

**`requirements.txt` highlights:**
```
fastapi>=0.111.0
uvicorn[standard]
langgraph>=0.1.0
langchain>=0.2.0
langchain-openai
torch>=2.2.0
torchvision
transformers>=4.40.0
tensorflow>=2.16.0
chromadb
pinecone-client
sqlalchemy
redis
python-multipart
python-jose[cryptography]
pydicom
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/auth/login` | Doctor login → JWT token |
| `POST` | `/upload/image` | Upload DICOM / JPEG image |
| `POST` | `/upload/ehr` | Upload EHR PDF or HL7/FHIR |
| `POST` | `/upload/labs` | Upload lab results CSV |
| `POST` | `/analyze` | Run full analysis (SSE stream) |
| `GET` | `/cases/{id}` | Retrieve past case findings |
| `GET` | `/health` | System health check |

---

## Example Output

```json
{
  "patient_id": "P-00234",
  "timestamp": "2026-05-10T14:32:00Z",
  "differential_diagnosis": [
    {
      "rank": 1,
      "condition": "Community-acquired pneumonia",
      "confidence": 0.87,
      "evidence": {
        "imaging": "Right lower lobe consolidation on chest X-ray (ViT confidence: 0.91)",
        "ehr": "Fever 38.9°C, productive cough for 5 days (BioBERT NER)",
        "labs": "WBC 14,200 cells/µL, CRP 84 mg/L (elevated)"
      }
    },
    {
      "rank": 2,
      "condition": "Pulmonary embolism",
      "confidence": 0.41,
      "evidence": {
        "imaging": "Wedge-shaped opacity — PE cannot be excluded",
        "labs": "D-dimer 1.8 µg/mL (elevated)"
      }
    }
  ],
  "recommended_actions": [
    "Start empirical antibiotics (amoxicillin-clavulanate)",
    "CT pulmonary angiography to rule out PE",
    "Blood cultures before antibiotic administration",
    "Repeat CXR at 48 hours"
  ]
}
```

---

## Compliance & Ethics

- **HIPAA** — All data encrypted at rest (AES-256) and in transit (TLS 1.3)
- **De-identification** — PHI removed before model inference using Presidio
- **Audit trail** — All access and model predictions logged with timestamps
- **Human-in-the-loop** — System is decision *support* only; final decision belongs to the clinician
- **Model cards** — Bias evaluations on demographic subgroups required before deployment
- **FDA SaMD** — Designed with Software as a Medical Device guidance in mind

---

## Roadmap

- [ ] DICOM viewer integration in the doctor dashboard
- [ ] FHIR R4 API for EHR system integration (Epic, Cerner)
- [ ] Federated learning across hospital networks (privacy-preserving)
- [ ] Multimodal LLM integration (GPT-4V / Gemini) for report generation
- [ ] Mobile app for ward round use
- [ ] Clinical trial matching based on patient profile

---

## License

MIT License — see `LICENSE` for details.

> **Disclaimer:** This system is intended as a clinical decision *support* tool only. It does not replace the judgment of a licensed medical professional. All outputs must be reviewed and validated by a qualified clinician before any clinical action is taken.
