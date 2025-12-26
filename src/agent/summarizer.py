from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import os
LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-4o-mini')

class Summarizer:
    def __init__(self):
        self.llm = ChatOpenAI(model=LLM_MODEL, temperature=0.0)

    def summarize_project(self, project_summary: str):
        prompt = PromptTemplate(input_variables=['summary'], template='"""Summarize the important conventions and hotspots in the following project summary for initializing an agent:\n{summary}\nProvide 4-6 concise bullet points."""')
        chain = LLMChain(llm=self.llm, prompt=prompt)
        return chain.run({'summary': project_summary})

    def compress_decisions(self, decisions: str):
        prompt = PromptTemplate(input_variables=['decisions'], template='Compress the following decision log into a short memory for future sessions:\n{decisions}\nKeep it under 150 tokens.')
        chain = LLMChain(llm=self.llm, prompt=prompt)
        return chain.run({'decisions': decisions})
