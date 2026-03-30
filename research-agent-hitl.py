# Research AI Agent with Human-in-the-Loop (TESTED VERSION)
import sqlite3
from datetime import datetime
 
# LangChain Core
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain.tools import tool
 
# LangChain Community 
from langchain_community.tools import (
    DuckDuckGoSearchResults,
    WikipediaQueryRun,
    ArxivQueryRun
) 
from langchain_community.utilities import (
    DuckDuckGoSearchAPIWrapper,
    WikipediaAPIWrapper,
    ArxivAPIWrapper
)
 
# LangGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
 
# Model
from langchain_ollama import ChatOllama
 
 
# --- RESEARCH TOOLS ---
 
ddgs_wrapper = DuckDuckGoSearchAPIWrapper(max_results=5)
ddgs_web_search_tool = DuckDuckGoSearchResults(
    api_wrapper=ddgs_wrapper,
    name="web_search",
    description="Search the web for current information using DuckDuckGo. Use this tool to find recent news, articles, websites, and real-time data on any topic. Returns a list of search results with titles, snippets, and URLs."
)
 
wiki_wrapper = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=2000)
wiki_tool = WikipediaQueryRun(
    api_wrapper=wiki_wrapper,
    name="wikipedia",
    description="Query Wikipedia for encyclopedic knowledge on people, places, events, concepts, and historical topics. Use this tool when you need detailed, factual background information or well-established knowledge. Returns article summaries from Wikipedia."
)
 
arxiv_wrapper = ArxivAPIWrapper()
arxiv_tool = ArxivQueryRun(
    api_wrapper=arxiv_wrapper,
    name="arxiv",
    description="Search arXiv for academic and scientific research papers. Use this tool when the query involves scientific research, technical papers, machine learning, physics, mathematics, computer science, or other academic disciplines. Returns paper titles, authors, abstracts, and publication details."
)
 
@tool
def get_current_datetime() -> str:
    """Return the current date and time. Use this tool when you need to know today's date or the current time to provide timely and contextually accurate responses."""
    now = datetime.now()
    return now.strftime("%A, %B %d, %Y %I:%M %p")
 
tools = [ddgs_web_search_tool, wiki_tool, arxiv_tool, get_current_datetime]
 
SYSTEM_RESEARCH_PROMPT = """You are an expert research assistant with access to web search, Wikipedia, arXiv, and a datetime tool. Your goal is to provide thorough, accurate, and well-sourced answers to user queries.
 
## Research Strategy
- Break complex questions into sub-queries and investigate each one.
- Use **web_search** for current events, recent developments, and general information.
- Use **wikipedia** for established facts, historical context, and background knowledge.
- Use **arxiv** for scientific papers, technical research, and academic findings.
- Use **get_current_datetime** when time-sensitive context is needed.
- Cross-reference multiple sources to verify claims and ensure accuracy.
 
## Response Guidelines
- Cite your sources clearly, referencing where the information came from.
- Distinguish between well-established facts and emerging or uncertain findings.
- Present information in a structured, easy-to-read format.
- If the available information is insufficient or conflicting, state that transparently.
- Provide a concise summary followed by detailed findings when appropriate.
"""
 
# --- HUMAN-IN-THE-LOOP FUNCTIONALITY ---
 
def ask_human_approval(tool_calls):
    """Ask user for approval before executing tool calls."""
    print("\n" + "="*60)
    print("🔔 TOOL CALL REQUEST - Human Approval Required")
    print("="*60)
    
    for i, tc in enumerate(tool_calls, 1):
        print(f"\n[{i}] Tool: {tc['name']}")
        if 'args' in tc and tc['args']:
            print(f"    Arguments: {tc['args']}")
    
    print("\n" + "-"*60)
    
    while True:
        response = input("Approve? (yes/no): ").strip().lower()
        if response in ['yes', 'y']:
            return True
        elif response in ['no', 'n']:
            return False
        else:
            print("Please enter 'yes' or 'no'")
 
 
def run_agent_with_human_approval(agent, query, config):
    """Run agent with human-in-the-loop approval for tool calls."""
    
    input_messages = [HumanMessage(content=query)]
    
    # Step 1: Let agent decide what tools to call
    result = agent.invoke({"messages": input_messages}, config)
    
    while True:
        last_message = result["messages"][-1]
        
        # If agent wants to use tools
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            
            # Ask human for approval
            approved = ask_human_approval(last_message.tool_calls)
            
            if approved:
                print("\n✅ Approved! Executing tools...\n")
                # Continue execution - agent will call tools
                result = agent.invoke(result, config)
                
            else:
                print("\n❌ Rejected! Agent will respond without tools.\n")
                # Force agent to give final answer without tools
                result["messages"].append(HumanMessage(
                    content="User rejected tool use. Please answer based on your knowledge without using tools."
                ))
                result = agent.invoke(result, config)
                break
        
        # If agent gives final text response
        elif isinstance(last_message, AIMessage) and last_message.content:
            print(f"\n🤖 Agent Response:\n{last_message.content}\n")
            break
        
        # If tool results are back, continue
        elif isinstance(last_message, ToolMessage):
            result = agent.invoke(result, config)
        
        else:
            break
 
 
def create_research_agent():
    """Create the research agent."""
    llm = ChatOllama(
        model="minimax-m2.5:cloud",
        temperature=0
    )
 
    memory = MemorySaver()
 
    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        state_modifier=SYSTEM_RESEARCH_PROMPT
    )
 
    return agent
 
 
def banner():
    """Display banner"""
    print("="*60)
    print("🔬 Research AI Agent with Human-in-the-Loop")
    print("="*60)
    print("Tools: Web Search, Wikipedia, arXiv, DateTime")
    print("Type 'quit' or 'exit' to end session")
    print("="*60 + "\n")
 
 
def main():
    banner()
    agent = create_research_agent()
 
    config = {"configurable": {"thread_id": "research-session-1"}}
 
    while True:
        try:
            query = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        
        if not query:
            continue
 
        if query.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Happy researching!")
            break
        
        try:
            run_agent_with_human_approval(agent, query, config)
        except Exception as err:
            print(f"\n❌ Error: {err}")
            import traceback
            traceback.print_exc()
 
 
if __name__ == "__main__":
    main()
 