import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import TokenTextSplitter

from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.messages import SystemMessage
from langchain_core.prompts import (PromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate)
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

#cache the PDF loading aand splitting runs once
@st.cache_resource
def load_docs():
    loader_pdf = PyPDFLoader("Intro_to_AI_Transcript.pdf")
    docs_list = loader_pdf.load()

    token_splitter = TokenTextSplitter(
        encoding_name = "cl100k_base", 
        chunk_size = 500, 
        chunk_overlap = 50)

    return token_splitter.split_documents(docs_list)

#cache the vectorstore runs once
@st.cache_resource
def load_vectorstore():
    docs_list_tokens_split = load_docs()
    embeddings = GoogleGenerativeAIEmbeddings(
        model = "models/gemini-embedding-001", 
        google_api_key = api_key)
    if not os.path.exists("./intro-to-ai"):
        print("Building Vectorstore for the first time...")

        vectorstore = Chroma.from_documents(
        documents = docs_list_tokens_split, 
        embedding = embeddings,
        persist_directory = "./intro-to-ai"
        )

        print(" Vectorestore saved! ")
    else:
        print("Loading Existing Vectorstore...")
        vectorstore = Chroma(
            persist_directory="./intro-to-ai", 
            embedding_function=embeddings)
        print(" Vectorstore loaded! ")
    return vectorstore

#cache the chain runs once
@st.cache_resource
def load_chain():
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {'k': 1,
                        'lambda_mult': 0.7}
        )

    PROMPT_RETRIEVING_S = '''You will receive a question from a student taking the Intro to AI course.
Answer the question using only the provided context.'''
    PROMT_TEMPLATE_RETRIEVING_H = '''This is the question:
{question}
This is the context:
{context}'''
    prompt_retrieving_s = SystemMessage(PROMPT_RETRIEVING_S)
    prompt_template_retrieving_h = HumanMessagePromptTemplate.from_template(PROMT_TEMPLATE_RETRIEVING_H)

    chat_prompt_template_retrieving = ChatPromptTemplate([prompt_retrieving_s, prompt_template_retrieving_h])

    chat = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.7)

    str_output_parser = StrOutputParser()

    return ({'context': retriever, 'question': RunnablePassthrough()} 
             | chat_prompt_template_retrieving 
             | chat 
             | str_output_parser
            )
            
st.header("DoubleX chatbot", divider=True)

question = st.text_input("\nAsk something about the Intro to AI course:\n")

#st.title("My LangChain + Gemini App")

#user_input = st.text_input("Ask something:")

if st.button("Ask"):
    if question:
        try:
            chain = load_chain()
            response_placeholder = st.empty()
            response_text = ""

            result = chain.stream(question)
            for chunk in result:
                response_text += chunk
                response_placeholder.markdown(response_text)
        except Exception as e:
            st.error("⚠️ API quota exceeded or error occureed. please wait and try again.")
    else:
        st.warning("Please enter a question.", icon="⚠️")
    #response = llm.invoke(user_input)
    #st.write(response.content)