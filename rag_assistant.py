#This file contains the RAG logic organised as a class so dependencies can easily be updated. 

import anthropic
from ingest import load_faq_data, build_index

documents = load_faq_data()
index = build_index(documents)
claude_client = anthropic.Anthropic()

INSTRUCTIONS = '''
Your task is to answer the question from the course participants based on the provided context. 
If you don't know the answer, say you don't know.
Use the context to find relevant information and provide accurate answers.
'''

USER_PROMPT_TEMPLATE = """
Question: {question}
Context: {context}
"""


class RAG:
    def __init__(
        self,
        index,
        llm_client,
        instructions=INSTRUCTIONS,
        prompt_template=USER_PROMPT_TEMPLATE,
        course="llm-zoomcamp",
        model="claude-haiku-4-5-20251001"
    ):
        self.index = index #Anything with a search method i.e. minsearch, sqllitesearch (persistent storage)
        self.llm_client = llm_client
        self.instructions = instructions
        self.course = course
        self.prompt_template = prompt_template
        self.model = model

    def search(self, question, num_results=5): #Delegates to the index
        boost_dict = {"question": 2.0, "section": 0.5}
        filter_dict = {"course": self.course}
        return self.index.search(
            question,
            boost_dict=boost_dict,
            filter_dict=filter_dict,
            num_results=num_results
        )

    def build_context(self, search_results): #Format search results
        lines = []
        for doc in search_results:
            lines.append(doc["section"])
            lines.append("Q: " + doc["question"])
            lines.append("A: " + doc["answer"])
            lines.append("")
        return "\n".join(lines).strip()

    def build_prompt(self, question, search_results): #Format search results into a prompt
        context = self.build_context(search_results)
        prompt = self.prompt_template.format(
            question=question,
            context=context
        )
        return prompt.strip()

    def llm(self, prompt): #Send the prompt to the LLM and return the response
        message_history = [
            {"role": "user", "content": prompt}
        ]
        response = self.llm_client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.instructions,
            messages=message_history
        )
        return response.content[0].text

    def rag(self, question): #Wires it all together - search, build prompt, call LLM
        search_results = self.search(question)
        prompt = self.build_prompt(question, search_results)
        answer = self.llm(prompt)
        return answer


class OllamaRAG(RAG):
    def llm(self, prompt):
        response = self.llm_client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response['message']['content']