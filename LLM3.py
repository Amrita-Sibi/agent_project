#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
# tavly tool 

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from dotenv import load_dotenv 
import os

load_dotenv()

tavily_api_key=os.getenv("TAVILY_API_KEY")

tavily_search=TavilySearchAPIWrapper(
    tavily_api_key=tavily_api_key
)

search_tool=TavilySearchResults(
    api_wrapper=tavily_search,
    max_result=3
)

result=search_tool.invoke("what is national animal of India?")
print(result)