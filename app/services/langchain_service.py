from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.tools import WikipediaQueryRun
from langchain.agents import initialize_agent, Tool
from langchain.memory import ConversationBufferMemory
from app.utils.config import settings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.utilities import WikipediaAPIWrapper

import os

class LangchainService:
    def __init__(self):
        self.embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=settings.GEMINI_API_KEY)
        self.llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=settings.GEMINI_API_KEY, temperature=0.2)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
        self.memory = ConversationBufferMemory(memory_key="chat_history")
        self.wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

    def create_vectorstore(self, texts):
        docs = self.text_splitter.create_documents(texts)
        vectorstore = FAISS.from_documents(docs, self.embedding)
        return vectorstore

    def get_qa_chain(self, vectorstore):
        retriever = vectorstore.as_retriever()
        return RetrievalQA.from_chain_type(llm=self.llm, retriever=retriever)

    def get_agent(self, vectorstore):
        """
        Returns a Langchain agent that can:
        - Use Wikipedia for general knowledge
        - Retrieve from the provided vectorstore (PDF chunks)
        - Use Gemini LLM for reasoning
        """
        from langchain.chains import RetrievalQA
        # Wikipedia tool
        wikipedia_tool = Tool(
            name="Wikipedia",
            func=self.wikipedia_tool.run,
            description="Useful for answering questions about general knowledge from Wikipedia."
        )
        # Vector DB tool (PDF chunks)
        retriever = vectorstore.as_retriever()
        pdf_qa_chain = RetrievalQA.from_chain_type(llm=self.llm, retriever=retriever)
        pdf_tool = Tool(
            name="PDF",
            func=lambda q: pdf_qa_chain.run(q),
            description="Useful for answering questions from the uploaded PDF(s) and their vector database."
        )
        # Agent with both tools
        tools = [wikipedia_tool, pdf_tool]
        agent = initialize_agent(
            tools=tools,
            llm=self.llm,
            agent="zero-shot-react-description",
            memory=self.memory,
            verbose=True
        )
        return agent

    def agentic_answer(self, question: str, vectorstore):
        """
        Use the agent to answer a question, leveraging Wikipedia, PDF vector DB, and Gemini LLM.
        """
        agent = self.get_agent(vectorstore)
        return agent.run(question)
