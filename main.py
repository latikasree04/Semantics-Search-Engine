import os
from langchain.schema import Document  #PDF
from langchain.embeddings import OpenAIEmbeddings
from langchain.docstore import InMemoryDocstore
from langchain.llms import OpenAI
import requests  #PDF
import joblib
import streamlit as st
import pickle
import time
import langchain
import faiss
from langchain.docstore import InMemoryDocstore #PDF
from langchain_openai import OpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chains.qa_with_sources.loading import load_qa_with_sources_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
import fitz  #PDF
#test
from dotenv import load_dotenv
#load_dotenv()
import config

with open('styles.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

st.title("Article/PDF Semantics Search")
st.sidebar.title("Article/PDF URLs")

urls = []
pdf_urls = []

for i in range(3):
  url = st.sidebar.text_input(f"Article URL {i + 1}")
  pdf_url = st.sidebar.text_input(f"PDF URL {i + 1}") #PDF
  urls.append(url)
  pdf_urls.append(pdf_url) #PDF

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "processed.faiss"

main_placeholder = st.empty()
llm = OpenAI(temperature=0.9, max_tokens=500)

if process_url_clicked:
  data = []

  if any(urls):
        loader = UnstructuredURLLoader(urls=[url for url in urls if url])
        main_placeholder.text("Data Loading from URLs has Started...")
        data.extend(loader.load())

    # PDF URLs Data Loading
  if any(pdf_urls):
      main_placeholder.text("Data Loading from PDF URLs has Started...")
      for pdf_url in [pdf_url for pdf_url in pdf_urls if pdf_url]:
        response = requests.get(pdf_url)
        pdf_path = "temp.pdf"
        with open(pdf_path, "wb") as f:
          f.write(response.content)
        doc = fitz.open(pdf_path)
        text = "".join([page.get_text() for page in doc])
        data.append(Document(page_content=text, metadata={"source": pdf_url}))
        os.remove(pdf_path)

  #split data
  text_splitter = RecursiveCharacterTextSplitter(
    separators=['\n\n', '\n', '.' ','],
    chunk_size = 1000
  )
  main_placeholder.text("Text Splitting has Started...")
  docs = text_splitter.split_documents(data)

  #create embeddings and save it to FAISS Index
  embeddings = OpenAIEmbeddings()
  vectorindex_openai = FAISS.from_documents(docs, embeddings)
  faiss.write_index(vectorindex_openai.index, file_path)

  main_placeholder.text("Embedding Vector has Started...")
  time.sleep(2)

  docstore = vectorindex_openai.docstore
  index_to_docstore_id = vectorindex_openai.index_to_docstore_id

  with open("docstore.pkl", "wb") as f:
      pickle.dump(docstore, f)
  with open("index_to_docstore_id.pkl", "wb") as f:
      pickle.dump(index_to_docstore_id, f)

embeddings = OpenAIEmbeddings()
query = main_placeholder.text_input("Question: ")

if query:
    if os.path.exists(file_path):
        loaded_index = faiss.read_index(file_path)

        # Load the document store and index to docstore ID
        with open("docstore.pkl", "rb") as f:
            docstore = pickle.load(f)

        with open("index_to_docstore_id.pkl", "rb") as f:
            index_to_docstore_id = pickle.load(f)

        # Reconstruct the FAISS object
        vector_store = FAISS(
            index=loaded_index,
            docstore=docstore,
            index_to_docstore_id=index_to_docstore_id,
            embedding_function=embeddings.embed_query
        )

        # Create the retriever
        retriever = vector_store.as_retriever()

        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever)
        result = chain({"question": query}, return_only_outputs=True)
        st.header("Answer")
        st.subheader(result["answer"])

        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources: ")
            sources_list = sources.split("\n")
            for source in sources_list:
                st.write(source)