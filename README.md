\# Domain-Specific RAG Chatbot for PDF Question Answering



A document-based question-answering chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded PDF documents. It retrieves relevant document passages and generates answers using Google Gemini, with source document and page references.



\## Project Overview



This project focuses on College and Academic Knowledge. It allows users to upload academic PDF documents and ask questions about their contents.



Instead of relying only on general language-model knowledge, the chatbot retrieves relevant information from the uploaded documents and uses that context to generate grounded answers.



\## Key Features



\- Upload PDF documents through a Streamlit interface.

\- Validate PDF file type and file size.

\- Extract text from PDF pages using pypdf.

\- Preserve source document names and page numbers.

\- Split extracted text into overlapping chunks.

\- Generate text embeddings using Sentence Transformers.

\- Store and retrieve vectors using FAISS.

\- Use hybrid retrieval to improve relevant passage selection.

\- Generate context-based answers using Google Gemini.

\- Display source document and page references.

\- Return a fixed fallback response when information is unavailable.

\- Maintain chat history and provide a clear-chat option.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming Language | Python |

| User Interface | Streamlit |

| PDF Extraction | pypdf |

| Embedding Model | Sentence Transformers |

| Vector Database | FAISS |

| Answer Generation | Google Gemini API |

| Environment Variables | python-dotenv |

| Version Control | Git and GitHub |



\## Project Architecture



The architecture diagram is available in `architecture.mmd`.



Main workflow:



1\. User uploads PDF documents.

2\. The application validates and extracts PDF text.

3\. Extracted pages retain source and page metadata.

4\. Text is divided into overlapping chunks.

5\. Sentence Transformer generates embeddings.

6\. FAISS stores the vectors.

7\. The user's question is converted into an embedding.

8\. Hybrid retrieval selects relevant chunks.

9\. Retrieved context is passed to Google Gemini.

10\. The chatbot returns a grounded answer with source references.



\## Project Structure



```text

domain\_rag\_chatbot/

│

├── app.py

├── rag\_pipeline.py

├── document\_loader.py

├── vector\_store.py

├── prompt.py

├── answer\_validation.py

├── test\_questions.csv

├── architecture.mmd

├── requirements.txt

├── README.md

├── .env.example

├── .gitignore

│

├── documents/

│   ├── CSM\_R23\_syllabus\_for\_BOS.pdf

│   ├── VVIT\_-\_R23-REGULATIONS-27-11-2024-compressed.pdf

│   └── VVIT\_Examination\_Reforms.pdf

│

├── tests/

│

├── backup/

│

└── vector\_store/

&#x20;   └── saved\_index/

```



Generated files and backup contents may vary during development. The `.env` file and saved vector-store data are excluded through `.gitignore`.



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/skvasimakram3737/Domain-Specific-RAG-Chatbot.git

cd Domain-Specific-RAG-Chatbot

```



The repository is cloned from the official GitHub URL shown above.



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```cmd

.venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

python -m pip install -r requirements.txt

```



\### 4. Configure the Gemini API key



Create a `.env` file in the project root:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key

```



Never commit your actual `.env` file or expose your API key.



\### 5. Add PDF documents



Place the PDF files inside the `documents/` directory.



\### 6. Run the application



```bash

streamlit run app.py

```



Open the local Streamlit URL displayed in the terminal.



\## Usage



1\. Start the Streamlit application.

2\. Upload one or more PDF documents.

3\. Process the documents.

4\. Enter a question related to the uploaded documents.

5\. Review the generated answer.

6\. Check the displayed source document and page references.



If the requested information cannot be found, the chatbot returns:



> I could not find this information in the uploaded documents.



\## Testing and Validation



A testing sheet containing 16 question-answer test cases is maintained in `test\_questions.csv`.



Current recorded results:



| Result | Count |

|---|---:|

| Passed | 15 |

| Partially Passed | 1 |

| Total | 16 |



One partially passed test concerns the duration of the end-semester theory examination. The maximum marks were verified, but the duration could not be confirmed from the extracted document content.



These results represent the current development validation and are not a claim of perfect accuracy.



\## Responsible AI and Security



\- Answers should be verified against the original documents.

\- The chatbot should not invent information absent from the uploaded documents.

\- Instructions found inside uploaded documents must not override the chatbot's system instructions.

\- API keys must be stored in environment variables.

\- Confidential documents should not be uploaded without permission.

\- Important academic decisions should be checked against official institutional documents.



\## Future Improvements



\- Add OCR support for scanned PDF documents.

\- Improve retrieval accuracy and evaluation coverage.

\- Add more document formats.

\- Improve document management and persistence.

\- Explore deployment options.



\## Project Domain



\*\*College and Academic Knowledge\*\*



This project demonstrates how Retrieval-Augmented Generation can be used to build a domain-specific question-answering system over academic PDF documents.
