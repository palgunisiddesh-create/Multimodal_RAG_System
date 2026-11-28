Multimodal Retrieval-Augmented Generation (RAG) System Using FAISS and Ollama

Project Procedure

1. User Login

The user opens the Streamlit web application.

User or Admin logs in to access the dashboard.

The user connects to the system.

2. Document Upload

The user uploads PDF documents or image files.

The system accepts the supported file formats.

Uploaded files are passed for content extraction.

3. Content Extraction

PyMuPDF and pdfplumber are used to extract text from PDF files.

Tesseract OCR extracts text from scanned images.

BLIP is used to generate image descriptions.

Extracted information is prepared for processing.

4. Text Preprocessing and Chunking

The extracted content is cleaned and processed.

Large text is divided into smaller chunks.

Chunk overlap helps preserve important context.

5. Embedding Generation

Sentence Transformers converts text chunks into numerical vectors called embeddings.

These embeddings represent the meaning of the content.

6. FAISS Vector Database

FAISS stores the generated embeddings.

It performs similarity searches to identify relevant information.

Relevant document chunks are retrieved based on the user's question.

7. Question Processing

The user enters a question in the Streamlit dashboard.

The question is converted into an embedding.

FAISS searches for the most relevant content.

8. Answer Generation Using Ollama

Retrieved information is passed as context to the Ollama language model.

The local Llama 3.2 model uses the retrieved information to generate an answer.

This process helps provide context-based responses.

9. Displaying Results

The generated answer is displayed in the Streamlit dashboard.

Users can ask additional questions about uploaded documents.

10. RAG and Without-RAG Comparison

The system compares answers generated with retrieved document context against answers generated without retrieval.

This helps demonstrate the usefulness of the RAG approach.

Technologies Used

Python

Streamlit

FAISS

Ollama (Llama 3.2)

Sentence Transformers

PyMuPDF

pdfplumber

Tesseract OCR

BLIP

PIL (Pillow)

Expected Outcome

The system provides a user-friendly platform for retrieving information from uploaded PDF documents and images. It combines multimodal content extraction, FAISS-based similarity search, and Ollama-based answer generation to provide context-aware responses.

Author

Palguni B.S.
