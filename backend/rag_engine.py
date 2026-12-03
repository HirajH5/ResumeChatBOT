from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ResumeOutputParser(StrOutputParser):
    def parse(self, text: str) -> str:
        answer = super().parse(text).strip()
        if "Not mentioned in the resume." in answer:
            return "Not mentioned in the resume."
        return answer


def build_rag_chain(pdf_path: str) -> Runnable:
    vectorstore = create_vectorstore(load_and_split_pdf(pdf_path))
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                'You are a technical recruiter answering questions about a resume. '
                'Answer only using facts explicitly present in the retrieved resume '
                'context. Do not infer, extrapolate, or use outside knowledge. If '
                'the requested information is not present in the context, the entire '
                'response must be exactly "Not mentioned in the resume." with no '
                'explanation or other text. Keep supported answers concise. Do not '
                'combine facts from separate resume sections or assign a skill to a '
                'project unless that project description explicitly states it.\n\n'
                "Retrieved resume context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    llm = ChatOllama(
        model="deepseek-r1:7b",
        temperature=0,
        reasoning=False,
        num_predict=1024,
    )
    return (
        {
            "context": retriever
            | (lambda documents: "\n\n".join(document.page_content for document in documents)),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | ResumeOutputParser()
    )


def create_vectorstore(splits: list[Document]) -> Chroma:
    if not splits:
        raise ValueError("Cannot create a vector store without document chunks.")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma.from_documents(documents=splits, embedding=embeddings)


def load_and_split_pdf(pdf_path: str) -> list[Document]:
    documents = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    splits = splitter.split_documents(documents)
    if not splits:
        raise ValueError("The PDF contains no extractable text.")
    return splits