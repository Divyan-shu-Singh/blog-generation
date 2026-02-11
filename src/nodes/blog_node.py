from src.states.blogstate import BlogState, Blog
from langchain_core.messages import HumanMessage

class BlogNode:
    def __init__(self, llm):
        self.llm = llm
    def title_creation(self, state : BlogState):
        if "topic" in state and state["topic"]:
            prompt = """
                    You're are an expert blg content writer. Use markdown formatting. Generate a blog title for the topic: {topic}.
                    This title should be creative and SEO friendly.
                     """
    
            system_message = prompt.format(topic = state["topic"])
            response = self.llm.invoke(system_message)
            return {"blog" : {"title": response.content}}
    
    def content_generation(self, state : BlogState):
        if "topic" in state and state["topic"]:
            prompt = """
                    You're are an expert blg content writer. Use markdown formatting. Generate a detailed blog content with detailed breakdown for the topic: {topic}.
                    This title should be creative and SEO friendly.
                     """
    
            system_message = prompt.format(topic = state["topic"])
            response = self.llm.invoke(system_message)
            return {"blog" : {"title": state["blog"]["title"], "content": response.content}}
        
    def translation(self, state : BlogState):
        traslation_prompt = """
                            Translate the content to {current_language}.
                            - Maintain the original tone, style, and formatting.
                            - Adapt cultural references and idioms to be appropriate for {current_language}.
                            
                            ORIGINAL CONTENT:
                            {blog_content} 
                            """
                            
        blog_content = state["blog"].content
        messages = [
            HumanMessage(traslation_prompt.format(current_language = state["current_language"]), blog_content = blog_content)
        ]
        translated_content = self.llm.with_structured_output(Blog).invoke(messages)
        
        return {"blog" : {"title": translated_content["title"], "content": translated_content["content"]}}
    
    def route_decision(self, state : BlogState):
        if state["current_language"] == "hindi":
            return "hindi"
        elif state["current_language"] == "french":
            return "french"
        else:
            return state["current_language"]
        
    def route(self, state : BlogState):
        return {"current_language": state["current_language"]}