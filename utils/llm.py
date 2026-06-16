import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from dotenv import load_dotenv

load_dotenv()

def get_gemini_llm(model="gemini-3.5-flash", temperature=0.3):
    """
    Initializes the Google Gemini LLM.
    Available models: gemini-3.5-flash, gemini-1.5-pro, gemini-3.5-flash
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables.")
    
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key)

def generate_answer(llm, context, query):
    """
    Generates an answer based on retrieved context and user query.
    """
    template = """
    You are an expert AI Research Assistant. Use the provided context to answer the user's question.
    If you don't know the answer based on the context, say that you don't know, but try to provide useful insights from the available data.
    
    Context:
    {context}
    
    Question:
    {query}
    
    Answer (Please include source citations like [Source: filename.pdf, Page: X] if available):
    """
    prompt = PromptTemplate(template=template, input_variables=["context", "query"])
    chain = LLMChain(llm=llm, prompt=prompt)
    
    response = chain.run({"context": context, "query": query})
    return response

def generate_summary(llm, text):
    """
    Generates a concise summary of the provided text.
    """
    template = "Summarize the following research text concisely while retaining key findings and data:\n\n{text}\n\nSummary:"
    prompt = PromptTemplate(template=template, input_variables=["text"])
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(text=text)

def generate_notes(llm, text):
    """
    Converts research text into structured study notes.
    """
    template = "Convert the following text into well-structured markdown notes with bullet points, headings, and bold key terms:\n\n{text}\n\nNotes:"
    prompt = PromptTemplate(template=template, input_variables=["text"])
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(text=text)

def generate_mcqs(llm, text, num_questions=5):
    """
    Generates multiple choice questions from the text.
    """
    template = "Generate {num_questions} Multiple Choice Questions (MCQs) based on the text below. Include 4 options and the correct answer for each.\n\nText: {text}\n\nMCQs:"
    prompt = PromptTemplate(template=template, input_variables=["text", "num_questions"])
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(text=text, num_questions=num_questions)
