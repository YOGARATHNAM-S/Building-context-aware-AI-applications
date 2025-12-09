# Building Context-Aware AI Applications with Amazon Bedrock Knowledge Bases

A comprehensive workshop for implementing Retrieval-Augmented Generation (RAG) and advanced AI techniques using **Amazon Bedrock Knowledge Bases**. This hands-on repository demonstrates how to build production-ready, context-aware AI applications with optimal accuracy and multi-modal capabilities.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Prerequisites](#prerequisites)
- [Workshop Modules](#workshop-modules)
- [Getting Started](#getting-started)
- [Architecture Deep Dive](#architecture-deep-dive)
- [Technologies Used](#technologies-used)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This workshop focuses on building **context-aware AI applications** that can understand, retrieve, and generate responses based on your proprietary data. Unlike standard LLM applications, these systems can:

- Access and reason over your organization's documents and data
- Provide accurate, grounded responses with source attribution
- Handle multi-modal data (text, images, audio, video)
- Optimize retrieval accuracy through advanced chunking and filtering
- Implement responsible AI practices with contextual grounding
- Scale to structured and graph-based knowledge representations

**Source Repository**: [aws-samples/rag-workshop-amazon-bedrock-knowledge-bases](https://github.com/aws-samples/rag-workshop-amazon-bedrock-knowledge-bases)

---

## 🏗️ Architecture

### High-Level RAG Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RAG Application Flow                          │
└─────────────────────────────────────────────────────────────────────┘

1. DATA INGESTION PIPELINE
   ┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
   │ Data Sources │────▶│ Document Chunker │────▶│ Embeddings Gen  │
   └──────────────┘     └──────────────────┘     └─────────────────┘
        │                                                  │
        │                                                  ▼
   ┌────┴─────┐                                  ┌─────────────────┐
   │ • S3     │                                  │ Titan Embeddings│
   │ • Web    │                                  │ Model (Bedrock) │
   │ • APIs   │                                  └─────────────────┘
   │ • DBs    │                                           │
   └──────────┘                                           ▼
                                              ┌────────────────────────┐
                                              │ Vector Database (AOSS) │
                                              │   • Indexed Chunks     │
                                              │   • Metadata           │
                                              └────────────────────────┘

2. QUERY & RETRIEVAL PIPELINE
   ┌───────────────┐     ┌──────────────────┐     ┌────────────────┐
   │  User Query   │────▶│ Query Embeddings │────▶│ Vector Search  │
   └───────────────┘     └──────────────────┘     └────────────────┘
                                                            │
                                                            ▼
                                              ┌────────────────────────┐
                                              │ Retrieved Documents    │
                                              │  • Top-K Chunks        │
                                              │  • Metadata Filters    │
                                              │  • Re-ranked Results   │
                                              └────────────────────────┘
                                                            │
                                                            ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │             RESPONSE GENERATION (Bedrock FM)                     │
   │  ┌───────────┐  +  ┌──────────────┐  =  ┌───────────────────┐  │
   │  │  Context  │     │ User Query   │     │  Generated Answer │  │
   │  │ (Retrieved)│     │              │     │  + Citations      │  │
   │  └───────────┘     └──────────────┘     └───────────────────┘  │
   └─────────────────────────────────────────────────────────────────┘
```

### AWS Services Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    AWS Bedrock Knowledge Base Stack                   │
└──────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         Frontend Layer                               │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐   │
│  │   Jupyter    │  │  Streamlit   │  │   Custom Web Apps      │   │
│  │   Notebooks  │  │     UI       │  │                        │   │
│  └──────────────┘  └──────────────┘  └────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Amazon Bedrock Services                           │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │            Bedrock Knowledge Base (Managed RAG)              │  │
│  │  • RetrieveAndGenerate API  • Retrieve API                   │  │
│  │  • Multi-Data Source Support • Hybrid Search                 │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              │                                       │
│  ┌──────────────────────────┴───────────────────────────────────┐  │
│  │                                                               │  │
│  ▼                           ▼                       ▼           │  │
│  ┌─────────────────┐  ┌──────────────┐  ┌─────────────────────┐│  │
│  │ Foundation Models│  │  Embeddings  │  │   Guardrails        ││  │
│  │ • Claude 3.5     │  │ • Titan V2   │  │ • Content Filtering ││  │
│  │ • Nova Micro     │  │ • Cohere V3  │  │ • Context Grounding ││  │
│  │ • Claude Haiku   │  └──────────────┘  └─────────────────────┘│  │
│  └─────────────────┘                                             │  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Data Storage Layer                              │
│  ┌──────────────────┐  ┌────────────────────┐  ┌────────────────┐ │
│  │  Amazon S3       │  │ OpenSearch         │  │  Data Sources  │ │
│  │  • Documents     │  │ Serverless (AOSS)  │  │  • Web Crawler │ │
│  │  • Media Files   │  │ • Vector Indices   │  │  • Confluence  │ │
│  │  • Structured    │  │ • Metadata Store   │  │  • SharePoint  │ │
│  │    Data          │  └────────────────────┘  │  • Salesforce  │ │
│  └──────────────────┘                          └────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Orchestration Layer                             │
│  ┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐   │
│  │   LangChain    │  │    RAGAS         │  │   Custom Utils   │   │
│  │   Framework    │  │   (Evaluation)   │  │                  │   │
│  └────────────────┘  └──────────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 🔹 Managed RAG Pipeline
- **Fully Managed**: No infrastructure to manage for ingestion and retrieval
- **Auto-scaling**: Handles workload variations automatically
- **Multi-source**: Integrate S3, web, Confluence, SharePoint, Salesforce

### 🔹 Advanced Retrieval Techniques
- **Hybrid Search**: Combines semantic and keyword search
- **Metadata Filtering**: Filter results by custom attributes
- **Re-ranking**: Improve relevance with Cohere/Amazon rerank models
- **Query Reformulation**: Optimize queries for better retrieval

### 🔹 Multi-Modal Support
- **Text + Images**: Extract insights from documents with images
- **Audio/Video**: Transcribe and index multimedia content
- **Structured Data**: Query databases and CSV files

### 🔹 Optimization & Evaluation
- **Chunking Strategies**: Fixed-size, semantic, hierarchical
- **RAGAS Metrics**: Evaluate context relevancy, faithfulness, answer correctness
- **A/B Testing**: Compare retrieval configurations

### 🔹 Responsible AI
- **Contextual Grounding**: Detect and prevent hallucinations
- **Guardrails**: Content filtering and safety checks
- **Source Attribution**: Track answer provenance

---

## 📋 Prerequisites

### AWS Account Setup
- **AWS Account** with appropriate permissions
- **AWS CLI** configured with credentials
- **IAM Permissions** for:
  - Amazon Bedrock (model access & Knowledge Bases)
  - Amazon OpenSearch Serverless
  - Amazon S3
  - IAM role creation

### Foundation Model Access
Enable these models in **Amazon Bedrock Console** → **Model Access**:

| Model | Purpose |
|-------|---------|
| `amazon.nova-micro-v1:0` | Fast text generation |
| `anthropic.claude-3-5-sonnet-20240620-v1:0` | Advanced reasoning |
| `anthropic.claude-3-haiku-20240307-v1:0` | Cost-effective responses |
| `amazon.titan-embed-text-v2:0` | Text embeddings |
| `cohere.embed-english-v3` | Alternative embeddings |
| `cohere.rerank-v3-5:0` | Result re-ranking |

### Local Environment
- **Python 3.8+**
- **Jupyter Lab/Notebook**
- **pip** package manager

---

## 📚 Workshop Modules

### **Module 1: RAG Concepts** (`01-rag-concepts/`)

Master the fundamentals of RAG with Amazon Bedrock Knowledge Bases.

#### Notebooks:
1. **`01_create_ingest_documents_test_kb_multi_ds.ipynb`**
   - Create Knowledge Bases with multiple data sources
   - Ingest documents from S3, Web, Confluence, SharePoint
   - Test retrieval with sample queries
   
2. **`02_managed_retreiveandgenerate_and_streamapi.ipynb`**
   - Use RetrieveAndGenerate API (end-to-end RAG)
   - Implement streaming responses
   - Handle citations and source attribution

3. **`03_customized_rag_retreive_api_hybrid_search_langchain.ipynb`**
   - Custom RAG with Retrieve API
   - Implement hybrid search (semantic + keyword)
   - LangChain integration

4. **`04_customized_rag_retreive_api_langchain_evaluation_ragas.ipynb`**
   - Evaluate RAG performance with RAGAS
   - Metrics: Faithfulness, Answer Relevancy, Context Precision
   - Compare different retrieval strategies

5. **`05_document_level_kb_ingestion.ipynb`**
   - Document-level metadata and filtering
   - Custom chunking strategies
   - Bulk ingestion patterns

**Key Concepts**:
- Knowledge Base creation and configuration
- Data ingestion pipeline
- Vector indexing in OpenSearch Serverless
- Retrieval strategies

---

### **Module 2: Optimizing Accuracy** (`02-optimizing-accuracy-retrieved-results/`)

Advanced techniques to improve retrieval precision and relevance.

#### Notebooks:
1. **`advanced_chunking_options.ipynb`**
   - Fixed-size vs semantic chunking
   - Hierarchical chunking strategies
   - Chunk size optimization

2. **`metadata_filtering.ipynb`**
   - Filter by document attributes
   - Dynamic metadata extraction
   - Query-time filtering

3. **`csv_metadata_customization.ipynb`**
   - Structured data ingestion
   - CSV column mapping
   - Custom metadata schemas

4. **`autogenerated_metadata_filters.ipynb`**
   - AI-generated metadata tags
   - Automatic categorization
   - Semantic tagging

5. **`query_reformulation.ipynb`**
   - Query expansion techniques
   - Synonym handling
   - Multi-query strategies

6. **`re_ranking_using_kb.ipynb`**
   - Cohere Rerank integration
   - Amazon Rerank model
   - Score-based result ordering

**Optimization Goals**:
- Reduce irrelevant results
- Improve answer accuracy
- Minimize hallucinations

---

### **Module 3: Responsible AI** (`03-responsible-ai/`)

Implement safety, fairness, and transparency in AI applications.

#### Notebooks:
1. **`contextual_grounding.ipynb`**
   - Detect grounded vs ungrounded responses
   - Hallucination prevention
   - Confidence scoring

**Best Practices**:
- Always cite sources
- Validate generated content
- Implement content filtering
- Monitor for bias

---

### **Module 4: Multi-Modal RAG** (`04-multi-modal-rag/`)

Handle diverse data types beyond text.

#### 4.1 Audio & Video RAG (`audio-video-rag-using-kb/`)
1. **`01_data_prep_using_bda.ipynb`**
   - Bedrock Data Automation for transcription
   - Extract metadata from media files
   - Index transcripts

2. **`02_audio_video_rag_using_kb.ipynb`**
   - Query audio/video content semantically
   - Timestamp-based retrieval
   - Multi-modal search

#### 4.2 Text & Images RAG (`text-images-rag-using-kb/`)
1. **`text_images_rag_using_kb.ipynb`**
   - OCR and image understanding
   - Combined text-image retrieval
   - Visual question answering

**Use Cases**:
- Video content search
- Medical imaging + reports
- Product catalogs with images

---

### **Module 5: Structured RAG** (`05-structured-rag/`)

Query structured data sources like databases and spreadsheets.

#### Notebooks:
1. **`structured_rag_using_kb.ipynb`**
   - SQL database integration
   - CSV/Excel file querying
   - Structured + unstructured hybrid search

**Applications**:
- Business intelligence Q&A
- Financial data analysis
- Inventory queries

---

### **Module 6: Graph RAG** (`06-graph-rag/`)

Leverage graph structures for enhanced context understanding.

#### Notebooks:
1. **`01-graph-rag-using-kb.ipynb`**
   - Knowledge graph construction
   - Entity relationship extraction
   - Graph-based retrieval

**Advantages**:
- Better relationship understanding
- Multi-hop reasoning
- Complex query support

---

## 🚀 Getting Started

### 1. Clone/Navigate to Repository

```powershell
cd "c:\Users\YOGARATHNAM\OneDrive\Desktop\Aws WorkShop\Building context-aware AI applications"
```

### 2. Set Up Python Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# If you encounter execution policy errors:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

**Core Dependencies**:
```
boto3                  # AWS SDK
opensearch-py          # Vector database client
langchain==0.3.17      # LLM orchestration
langchain_aws==0.2.10  # AWS integrations
ragas==0.1.9          # RAG evaluation
pypdf                  # PDF processing
pandas                 # Data manipulation
```

### 4. Configure AWS Credentials

```powershell
aws configure
```

Provide:
- AWS Access Key ID
- AWS Secret Access Key
- Default region: `us-east-1` (or your preferred region)
- Output format: `json`

### 5. Enable Bedrock Model Access

1. Go to [Amazon Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Navigate to **Model Access** (left sidebar)
3. Click **Manage Model Access**
4. Enable required models (see Prerequisites)
5. Wait for approval (usually instant)

### 6. Start Jupyter Lab

```powershell
jupyter lab
```

### 7. Begin with Module 1

Open: `01-rag-concepts/01_create_ingest_documents_test_kb_multi_ds.ipynb`

---

## 🏛️ Architecture Deep Dive

### Data Ingestion Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                   INGESTION WORKFLOW                             │
└─────────────────────────────────────────────────────────────────┘

Step 1: DATA SOURCE CONNECTION
   ┌────────────────────────────────────────────────────────────┐
   │  Data Source Types:                                        │
   │  • Amazon S3 Buckets (PDF, TXT, DOCX, HTML)              │
   │  • Web Crawler (URLs, sitemaps)                           │
   │  • Confluence Spaces                                       │
   │  • SharePoint Sites                                        │
   │  • Salesforce Objects                                      │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 2: DOCUMENT PREPROCESSING
   ┌────────────────────────────────────────────────────────────┐
   │  • Parse documents (PDF, Word, HTML)                       │
   │  • Extract text and metadata                               │
   │  • Handle images (OCR if needed)                           │
   │  • Apply data source-specific transformations              │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 3: CHUNKING STRATEGY
   ┌────────────────────────────────────────────────────────────┐
   │  Option A: Fixed-Size Chunking                             │
   │    • 300-500 tokens per chunk                              │
   │    • Overlap: 10-20%                                       │
   │                                                             │
   │  Option B: Semantic Chunking                               │
   │    • Preserve paragraph boundaries                         │
   │    • Maintain context coherence                            │
   │                                                             │
   │  Option C: Hierarchical Chunking                           │
   │    • Parent-child relationships                            │
   │    • Multi-level context                                   │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 4: EMBEDDING GENERATION
   ┌────────────────────────────────────────────────────────────┐
   │  Bedrock Embeddings Model (Titan V2 / Cohere)             │
   │  • Convert chunks → 1024-dim vectors                       │
   │  • Batch processing (up to 25 chunks/call)                │
   │  • Rate limit handling                                     │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 5: VECTOR INDEXING
   ┌────────────────────────────────────────────────────────────┐
   │  OpenSearch Serverless Collection                          │
   │  • Store vectors in HNSW/IVF index                         │
   │  • Store metadata (source, page, author, date)             │
   │  • Create hybrid indices (vector + keyword)                │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 6: KNOWLEDGE BASE READY
   ┌────────────────────────────────────────────────────────────┐
   │  ✓ Searchable via Retrieve API                             │
   │  ✓ Ready for RetrieveAndGenerate API                       │
   │  ✓ Supports filters and re-ranking                         │
   └────────────────────────────────────────────────────────────┘
```

### Query Processing Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   RETRIEVAL WORKFLOW                             │
└─────────────────────────────────────────────────────────────────┘

Step 1: QUERY RECEPTION
   User Query: "What are the key features of Amazon Bedrock?"
                            ↓
Step 2: QUERY PREPROCESSING (Optional)
   ┌────────────────────────────────────────────────────────────┐
   │  • Query expansion                                         │
   │  • Synonym generation                                       │
   │  • Sub-query decomposition                                 │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 3: QUERY EMBEDDING
   ┌────────────────────────────────────────────────────────────┐
   │  Bedrock Embeddings Model                                  │
   │  Query → 1024-dim vector                                   │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 4: HYBRID SEARCH
   ┌────────────────────────────────────────────────────────────┐
   │  A) Semantic Search (Vector Similarity)                    │
   │     • Cosine similarity in vector space                    │
   │     • Find top-k most similar chunks                       │
   │                                                             │
   │  B) Keyword Search (BM25)                                  │
   │     • Traditional text matching                            │
   │     • Exact phrase matching                                │
   │                                                             │
   │  C) Fusion (RRF - Reciprocal Rank Fusion)                 │
   │     • Combine A + B scores                                 │
   │     • Balanced relevance                                   │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 5: METADATA FILTERING (Optional)
   ┌────────────────────────────────────────────────────────────┐
   │  Filter by:                                                │
   │  • Document type (PDF, HTML)                               │
   │  • Date range                                              │
   │  • Author, department, category                            │
   │  • Custom tags                                             │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 6: RE-RANKING (Optional)
   ┌────────────────────────────────────────────────────────────┐
   │  Cohere Rerank / Amazon Rerank Model                       │
   │  • Re-score top-N results                                  │
   │  • Consider query-document relevance deeply                │
   │  • Return top-K most relevant                              │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 7: CONTEXT ASSEMBLY
   ┌────────────────────────────────────────────────────────────┐
   │  Retrieved Chunks:                                         │
   │  1. [Score: 0.89] "Amazon Bedrock is a fully managed..."  │
   │  2. [Score: 0.85] "Key features include..."               │
   │  3. [Score: 0.82] "Foundation models available are..."    │
   │                                                             │
   │  + Citations (source URLs, page numbers)                   │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 8: GENERATION (if using RetrieveAndGenerate)
   ┌────────────────────────────────────────────────────────────┐
   │  Foundation Model (Claude 3.5 / Nova)                      │
   │                                                             │
   │  Prompt:                                                   │
   │  "Using the following context, answer the question:       │
   │   Context: [Retrieved chunks]                              │
   │   Question: [User query]                                   │
   │   Answer:"                                                 │
   │                                                             │
   │  ↓                                                          │
   │  Generated Answer + Citations                              │
   └────────────────────────────────────────────────────────────┘
                            ↓
Step 9: RESPONSE DELIVERY
   "Amazon Bedrock is a fully managed service offering 
    Foundation Models from leading AI companies. Key features
    include [...]"
    
   Sources: [document1.pdf, page 3], [document2.html]
```

### OpenSearch Serverless Configuration

```
┌─────────────────────────────────────────────────────────────────┐
│            OpenSearch Serverless (AOSS) Setup                    │
└─────────────────────────────────────────────────────────────────┘

Collection Configuration:
   ┌────────────────────────────────────────────────────────────┐
   │  Collection Name: bedrock-kb-{timestamp}                   │
   │  Type: Vector search                                       │
   │  Capacity: Auto-scaling (managed by AWS)                   │
   └────────────────────────────────────────────────────────────┘

Index Mapping:
   {
     "settings": {
       "index": {
         "knn": true,
         "knn.algo_param.ef_search": 512
       }
     },
     "mappings": {
       "properties": {
         "bedrock-knowledge-base-default-vector": {
           "type": "knn_vector",
           "dimension": 1024,
           "method": {
             "name": "hnsw",
             "engine": "faiss",
             "parameters": {
               "ef_construction": 512,
               "m": 16
             }
           }
         },
         "AMAZON_BEDROCK_TEXT_CHUNK": {
           "type": "text"
         },
         "AMAZON_BEDROCK_METADATA": {
           "type": "text"
         }
       }
     }
   }

Access Policies:
   • Data access policy: Allows Bedrock to read/write
   • Network policy: VPC endpoint or public access
   • Encryption: AWS managed keys (automatic)
```

---

## 🛠️ Technologies Used

### AWS Services
- **Amazon Bedrock**: Foundation models and Knowledge Bases
- **Amazon OpenSearch Serverless**: Vector database
- **Amazon S3**: Document storage
- **AWS IAM**: Access management
- **AWS Lambda**: (Optional) Custom processors

### Foundation Models
- **Text Generation**: Claude 3.5 Sonnet, Nova Micro, Claude Haiku
- **Embeddings**: Titan Embeddings V2, Cohere Embed V3
- **Re-ranking**: Cohere Rerank V3.5, Amazon Rerank V1

### Frameworks & Libraries
- **LangChain**: LLM application framework
- **RAGAS**: RAG evaluation metrics
- **OpenSearch Python Client**: Vector DB operations
- **Boto3**: AWS SDK for Python
- **Pandas**: Data manipulation
- **PyPDF**: PDF parsing

---

## 🎯 Best Practices

### 1. Chunking Strategy
```python
# Good: Semantic chunking with overlap
chunk_size = 400  # tokens
overlap = 50      # tokens
```

### 2. Metadata Design
```json
{
  "document_id": "doc123",
  "source": "s3://bucket/file.pdf",
  "page": 5,
  "section": "Introduction",
  "author": "John Doe",
  "date": "2024-01-15",
  "category": "technical"
}
```

### 3. Query Optimization
- Use specific queries (not too broad)
- Add filters when possible
- Limit results to top 3-5
- Enable re-ranking for critical applications

### 4. Evaluation
```python
# RAGAS Metrics to Track
- Faithfulness: > 0.8
- Answer Relevancy: > 0.75
- Context Precision: > 0.7
```

### 5. Cost Optimization
- Use Nova Micro for simple queries
- Claude Haiku for most use cases
- Claude Sonnet only for complex reasoning
- Batch embeddings generation
- Set appropriate chunk sizes

---

## 🐛 Troubleshooting

### Issue: "Model access denied"
**Solution**: Enable model access in Bedrock Console → Model Access

### Issue: "OpenSearch collection not ready"
**Solution**: Wait 5-10 minutes for collection to be Active state

### Issue: "Embedding dimension mismatch"
**Solution**: Ensure KB embedding model matches index configuration
- Titan V2: 1024 dimensions
- Cohere V3: 1024 dimensions (with dimension param)

### Issue: "No relevant results found"
**Solution**: 
- Check if ingestion job completed
- Verify document format is supported
- Try broader queries
- Check metadata filters aren't too restrictive

### Issue: "Rate limit exceeded"
**Solution**: 
- Implement exponential backoff
- Reduce batch size
- Request quota increase

### Issue: "Import errors in notebooks"
**Solution**:
```powershell
pip install -r requirements.txt --upgrade --force-reinstall
# Restart Jupyter kernel
```

---

## 📈 Performance Metrics

### Typical Latencies
- **Ingestion**: 1-5 minutes per 100 documents
- **Retrieve API**: 200-500ms
- **RetrieveAndGenerate**: 2-8 seconds (depending on FM)

### Scalability
- **Documents**: Up to millions
- **Queries**: Thousands per second (auto-scaled)
- **Data Sources**: Up to 5 per Knowledge Base

---

## 📚 Additional Resources

### AWS Documentation
- [Bedrock Knowledge Bases User Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)
- [Bedrock Model Access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)
- [OpenSearch Serverless](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless.html)

### API References
- [RetrieveAndGenerate API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_RetrieveAndGenerate.html)
- [Retrieve API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html)

### Community
- [AWS Samples GitHub](https://github.com/aws-samples)
- [LangChain Documentation](https://python.langchain.com/)
- [RAGAS Documentation](https://docs.ragas.io/)

---

## 🤝 Contributing

This is an AWS sample repository. For improvements or issues:
1. Check existing GitHub issues
2. Follow AWS sample contribution guidelines
3. Test changes thoroughly before submitting

---

## 📄 License

This library is licensed under the MIT-0 License. See the LICENSE file.

---

## ✨ Quick Start Commands

```powershell
# Complete setup
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
aws configure
jupyter lab

# Navigate to first notebook
# 01-rag-concepts/01_create_ingest_documents_test_kb_multi_ds.ipynb

# Happy Learning! 🚀
```

---

**Last Updated**: December 2025
