# Tourism Reviews Analyzer

**Sistema de análisis, clasificación temática y generación de descripciones a partir de comentarios turísticos mediante NLP y modelos de lenguaje locales.**

## Overview

Tourism Reviews Analyzer es un proyecto de procesamiento de lenguaje natural (NLP) diseñado para analizar comentarios y reseñas relacionadas con experiencias turísticas.

El sistema implementa un pipeline que combina técnicas tradicionales de procesamiento de texto, extracción de entidades nombradas (*Named Entity Recognition, NER*), modelado de tópicos mediante **BERTopic** y generación de texto mediante modelos de lenguaje locales (LLMs).

Su objetivo es transformar grandes conjuntos de comentarios no estructurados en información interpretable, identificando los principales temas de conversación, las entidades mencionadas y las características relevantes de las experiencias turísticas.

Además, utiliza modelos de lenguaje cuantizados en formato GGUF para generar títulos descriptivos e interpretaciones en lenguaje natural a partir de los tópicos identificados.

### Main features

- **Data loading:** Lectura de conjuntos de datos en formatos CSV y Excel.
- **Text preprocessing:** Normalización y preparación de comentarios turísticos.
- **Named Entity Recognition:** Identificación de entidades como ubicaciones, organizaciones y personas.
- **TF-IDF Vectorization:** Construcción de vocabularios y representación vectorial de los documentos.
- **Topic Modeling:** Identificación automática de grupos temáticos mediante BERTopic.
- **Topic-Entity Analysis:** Asociación de entidades nombradas con los tópicos identificados.
- **LLM-based Summarization:** Generación de títulos e interpretaciones descriptivas mediante LLMs locales.
- **Interactive Visualization:** Exploración de tópicos y sus relaciones mediante visualizaciones interactivas.

---

## Architecture

El proyecto está organizado como un pipeline modular. Cada componente implementa una responsabilidad específica y puede utilizarse independientemente de los demás.

### Processing pipeline

```mermaid
flowchart TD
    A([Start]) --> B[Load Dataset]
    B --> C[Data Loader]
    C --> D[Dataset Collection]

    D --> E[Preprocessing]
    E --> F[Extract Comments]

    F --> G[NER Extraction]
    F --> H[TF-IDF Vectorization]

    G --> I[Global Entity Statistics]
    H --> J[Filtered Vocabulary]
    J --> K[Topic Vectorizer]

    K --> L[BERTopic]
    G --> M[Topic-Entity Analyzer]
    L --> M

    M --> N[Topic-Entity Summary]
    N --> O[Entity Visualization]

    L --> P[Topic Representations]
    P --> Q[Topic Frequencies and Probabilities]

    Q --> R[Select Local LLM]
    R --> S[GGUF Model Initialization]

    S --> T[Descriptive Title Generation]
    S --> U[Topic Interpretation]

    T --> V[Generated Descriptions]
    U --> V

    V --> W[Topic Visualizations]
    W --> X[Bar Chart]
    W --> Y[Topic Hierarchy]
    W --> Z[Topic Distribution]

    X --> AA([Results])
    Y --> AA
    Z --> AA
```

### Pipeline description

The processing pipeline consists of the following stages:

1. **Data loading:** The input dataset is loaded using the `data_loader` class. The loader supports CSV and Excel files and returns a dictionary containing the loaded datasets.

2. **Preprocessing:** The `Preprocessor` class extracts and combines the relevant textual information. Depending on the dataset structure, it supports either `Titulo` + `Review` or `Comentarios` columns.

3. **Entity extraction:** The `NERextractor` class uses spaCy to identify named entities in the comments. The implementation supports filtering for locations (`LOC`), organizations (`ORG`) and persons (`PER`), as well as extracting all recognized entity types.

4. **Vocabulary construction:** The `Vectorizer` class builds a TF-IDF representation of the documents, applying Spanish stopword filtering and a maximum document frequency threshold.

5. **Topic modeling:** The resulting vocabulary is used to configure the topic vectorizer, which is subsequently passed to `TopicModeler`. This component implements BERTopic to identify thematic groups within the comments.

6. **Topic-Entity Analysis:** The `TopicNERAnalyzer` component combines topic assignments with named entities, generating a summary of the most frequent entities associated with each topic.

7. **LLM-based generation:** A local language model is initialized through `LlamaModel`. It receives the topic representations and generates descriptive titles and natural-language interpretations.

8. **Visualization:** Finally, the system generates interactive visualizations to explore topic frequencies, hierarchical relationships and topic distributions.

---

## Project Structure

A suggested repository organization is:

```text
Tourism-Reviews-Analyzer/
│
├── data/
│   ├── comentarios_cholula.xlsx
│   └── ...
│
├── model/
│   ├── chatgpt-5-q8_0.gguf
│   ├── Claude3.5-4B-Instruct.Q8_0.gguf
│   ├── google_gemma-3-4b-it-Q8_0.gguf
│   ├── Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
│   └── qwen2.5-3b-instruct-q4_k_m.gguf
│
├── src/
│   ├── main.py
│   ├── data_loader.py
│   ├── preproccessing.py
│   ├── vectorizer.py
│   ├── topic_model.py
│   ├── ner.py
│   ├── topicNer.py
│   └── llm_summary.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The structure above is illustrative. Adjust the paths according to the actual repository organization.*

---

## Modules

### 1. Data Loader

**Class:** `data_loader`

Responsible for loading datasets from different file formats.

Supported formats:

- CSV (`.csv`)
- Excel (`.xls`, `.xlsx`)

The class validates file existence and extensions before loading the data.

**Main method:**

```python
loader = data_loader("../data/comentarios_cholula.xlsx")
datasets = loader.load()
```

**Output:** A dictionary where each key represents a file path and each value contains its corresponding Pandas DataFrame.

### 2. Text Preprocessing

**Class:** `Preprocessor`

Performs lightweight text preparation and extracts the relevant textual information from the input dataset.

Supported input structures:

| Columns | Processing |
|---|---|
| `Titulo`, `Review` | Concatenates both fields into a single document. |
| `Comentarios` | Uses the comment column directly. |

Missing values are replaced with empty strings.

The class also initializes a stopword collection using NLTK.

```python
pre = Preprocessor(language="spanish")
docs = pre.transform(df)
```

**Output:** A list of textual documents ready for subsequent NLP operations.

### 3. Named Entity Recognition

**Class:** `NERextractor`

Uses spaCy to identify named entities in the comments.

The default Spanish language model is:

```text
es_core_news_md
```

The extractor supports two operating modes:

- Filtered extraction: LOC, ORG and PER.
- Unfiltered extraction: All entity types recognized by the spaCy model.

It also provides frequency-based entity statistics.

```python
ner = NERextractor(stop_words=pre.stopword)

entities = ner.extract_entities(
    docs,
    filter_types=False
)

top_entities = ner.get_top_entities()
```

**Main methods:**

| Method | Description |
|---|---|
| `extract_entities()` | Extracts entities from each document. |
| `top_entities()` | Calculates the most frequent entities. |
| `get_entities()` | Returns the extracted entities. |
| `get_top_entities()` | Retrieves the most frequent entities. |

### 4. Vectorization

**Class:** `Vectorizer`

Transforms textual documents into numerical representations using TF-IDF.

The implementation follows two stages:

**Stage 1: Vocabulary construction**

A global TF-IDF vectorizer is initialized using NLTK stopwords and a configurable `max_df` parameter.

```python
vec = Vectorizer(
    stopwords=pre.stopword,
    max_df=0.3
)

X, vocab = vec.build_vocab(docs)
```

**Stage 2: Topic vectorizer**

A second vectorizer is created using the previously obtained vocabulary. This vectorizer is passed to BERTopic.

```python
vector = vec.get_topic_vectorizer()
```

This approach allows the vocabulary to be filtered before topic modeling.

### 5. Topic Modeling

**Class:** `TopicModeler`

Implements BERTopic to discover thematic structures within the collection of comments.

The model uses:

- BERTopic for topic extraction.
- UMAP for dimensionality reduction.
- TF-IDF for topic representation.
- Cosine distance for neighborhood analysis.

The default UMAP configuration is:

```python
UMAP(
    n_neighbors=2,
    n_components=2,
    metric="cosine",
    random_state=42
)
```

The topic model can also receive additional BERTopic parameters through its constructor.

Example:

```python
tp = TopicModeler(
    vector,
    params={
        "min_topic_size": 2
    }
)

topics, probabilities = tp.fit(docs)
```

**Main outputs:**

- `topics`: Topic assignment for each document.
- `probs`: Topic probability information.
- `freq_info`: DataFrame containing topic statistics and representations.
- `topic_titles`: Textual representations derived from the topic keywords.

**Visualization methods:**

| Method | Description |
|---|---|
| `visualize_barchart()` | Displays the most representative words for each topic. |
| `visualize_hierarchy()` | Displays the hierarchical relationships between topics. |
| `visualize_topics()` | Displays the topic distribution in a two-dimensional space. |
| `plot_wordcloud()` | Generates a word cloud for a specific topic or the entire corpus. |

### 6. Topic-Entity Analysis

**Class:** `TopicNERAnalyzer`

Integrates BERTopic and NER to identify which entities are associated with each discovered topic.

Instead of analyzing entity frequencies globally, this component associates entities with the topic assigned to their corresponding documents.

The process consists of:

1. Training the topic model.
2. Extracting named entities from the documents.
3. Associating each document's entities with its assigned topic.
4. Calculating the most frequent entities for each topic.
5. Generating a structured summary.

Example:

```python
analyzer = TopicNERAnalyzer(tp, ner)

topic_entity_summary = analyzer.fit(docs)
```

The resulting DataFrame contains:

| Column | Description |
|---|---|
| `topic_id` | Identifier assigned to the topic. |
| `topic_title` | Keyword-based topic representation. |
| `entities` | Five most frequent entities associated with the topic. |

The component also provides a visualization method to explore entities within a specific topic.

```python
analyzer.visualize_topic_entities(topic_id=0)
```

### 7. LLM-based Summarization

**Class:** `LlamaModel`

Provides the interface between the topic modeling pipeline and locally executed language models.

The implementation uses `llama.cpp` through the `llama_cpp` Python package and supports models distributed in GGUF format.

Available model configurations in the current implementation:

| Identifier | Model |
|---|---|
| `gpt_5` | ChatGPT-5 GGUF |
| `claude` | Claude 3.5 GGUF |
| `gemma` | Gemma 3 4B |
| `meta` | Llama 3.1 8B Instruct |
| `qwen` | Qwen 2.5 3B Instruct |

*These identifiers refer to the local GGUF files configured by the project. They are not official integrations with the respective hosted APIs.*

Two generation tasks are implemented:

**Descriptive title generation**

```python
descriptive_titles = llama.request_title(
    freq["Representation"]
)
```

Generates a descriptive title for each topic based on its representative keywords.

**Topic interpretation**

```python
descriptive_interpretations = llama.request_interpretation(
    freq["Representation"]
)
```

Generates a short natural-language interpretation (2–3 sentences) describing the semantic context of each topic.

The prompts are configured in Spanish and oriented toward tourism-related content.

---

## Installation

### Requirements

The project requires Python and the following main dependencies:

- pandas
- numpy
- nltk
- spacy
- scikit-learn
- umap-learn
- bertopic
- wordcloud
- matplotlib
- llama-cpp-python

### Environment setup

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd Tourism-Reviews-Analyzer
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Install the Spanish spaCy model:

```bash
python -m spacy download es_core_news_md
```

The NLTK stopwords corpus is downloaded automatically when the `Preprocessor` is initialized.

### Local language models

Place the GGUF model files inside the `model/` directory.

Update the paths in `Llms_modelos` within `main.py` to match the downloaded models.

The project uses `llama-cpp-python`, which can be configured for CPU or compatible GPU acceleration.

---

## Usage

Once the environment and local models have been configured, execute:

```bash
python src/main.py
```

The current entry point loads:

```python
chol = "../data/comentarios_cholula.xlsx"

loader = data_loader(chol)
datasets = loader.load()
```

The system then processes the available dataset and requests the user to select a local language model.

Example:

```text
Modelos disponibles:

gpt_5
claude
gemma
meta
qwen

Modelo que necesitas: qwen
```

After selecting a model, the pipeline generates descriptive titles, topic interpretations and interactive visualizations.

---

## Results and Visualizations

The system produces several types of outputs that allow the exploration of tourist reviews from different perspectives.

### 1. Topic Frequency and Representation

Displays the most frequent topics and their representative keywords.

### 2. Topic Hierarchy

Explores the hierarchical relationships between discovered topics, allowing the identification of broader thematic structures.

### 3. Topic Distribution

Provides a two-dimensional representation of the discovered topics.

### 4. Topic-Entity Association

Identifies the most frequently mentioned entities within each topic.

### 5. LLM-generated Descriptions

Produces human-readable titles and interpretations from the representative keywords of each topic.

These descriptions aim to make the discovered thematic structures easier to interpret without requiring direct inspection of the underlying keyword representations.

---

## Limitations and Considerations

- Topic quality depends on the number, diversity and quality of the input comments.
- BERTopic may assign some documents to the outlier topic (`-1`).
- NER performance depends on the spaCy language model and the characteristics of the input text.
- Topic-Entity associations depend on the quality of both topic assignments and entity extraction.
- LLM-generated descriptions are based on representative topic keywords and may not capture every detail of the original comments.
- Local LLM inference requires sufficient RAM or VRAM depending on the model size and quantization.
- The current implementation processes one dataset at a time and stops after the first iteration.

---

## Future Work

Potential improvements include:

- Integrating aspect-based sentiment analysis (ABSA).
- Incorporating semantic embeddings for more accurate topic representations.
- Improving topic descriptions by incorporating representative original comments.
- Adding evaluation metrics for topic coherence and topic diversity.
- Implementing comparative analysis across different tourist destinations.
- Exporting the generated summaries into structured reports.
- Supporting batch processing of multiple datasets.
- Developing a graphical interface for interactive exploration.

---

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NLTK | Stopword processing |
| spaCy | Named Entity Recognition |
| Scikit-learn | TF-IDF vectorization |
| UMAP | Dimensionality reduction |
| BERTopic | Topic modeling |
| llama.cpp | Local LLM inference |
| GGUF | Quantized language model format |
| Matplotlib | Visualization |
| Plotly / BERTopic | Interactive topic visualization |

---

## License

Specify the repository license here.

---

**Project:** Tourism Reviews Analyzer  
**Domain:** Natural Language Processing / Tourism Analytics  
**Approach:** Topic Modeling + Named Entity Recognition + Local LLM Summarization
