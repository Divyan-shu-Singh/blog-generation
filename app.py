from fastapi import FastAPI, Request
import uvicorn
from src.graphs.graph_builder import GraphBuilder
from src.llms.groqllm import GroqLLM
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

@app.post("/blogs")
async def create_blogs(request : Request):
    data = await request.json()
    topic = data.get("topic", "")
    language = data.get("language","")
    
    groqllm = GroqLLM()
    llm = groqllm.get_llm()
    
    graph_builder = GraphBuilder(llm= llm)
    
    if topic and language == "" :
        graph = graph_builder.setup_graph(usecase="topic")
        state = graph.invoke({"topic":topic})
    else:
        graph = graph_builder.setup_graph(usecase="language")
        state = graph.invoke({"topic":topic, "current_language":language})
        
    
    return {"data":state}


if __name__ == "__main__":
    uvicorn.run("app:app", host= "0.0.0.0", port = 8000, reload= True )