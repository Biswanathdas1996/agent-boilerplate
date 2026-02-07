"""
LangChain Agent with Web Search and PDF Export Tools
"""
import os
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_community.llms import BaseLLM
from langchain_core.outputs import LLMResult, Generation
from typing import Any, List, Mapping, Optional

from tools import web_search, export_to_pdf
from ai_service import ai_service


class PwCGenAILLM(BaseLLM):
    """Custom LLM wrapper for PwC GenAI service."""
    
    temperature: float = 0.7
    
    @property
    def _llm_type(self) -> str:
        return "pwc_genai"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Call the PwC GenAI API."""
        return ai_service.call_genai(
            prompt=prompt,
            temperature=self.temperature
        )
    
    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate responses for multiple prompts."""
        generations = []
        for prompt in prompts:
            text = self._call(prompt, stop=stop, **kwargs)
            generations.append([Generation(text=text)])
        return LLMResult(generations=generations)
    
    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """Get identifying parameters."""
        return {"temperature": self.temperature}


def main():
    # Load environment variables
    load_dotenv()
    
    # Verify API keys
    if not (os.getenv("PWC_GENAI_API_KEY") or os.getenv("GEMINI_API_KEY")):
        print("Error: PWC_GENAI_API_KEY not found. Please set it in your .env file")
        return
    
    # Initialize the LLM
    llm = PwCGenAILLM(temperature=0.7)
    
    # Define the tools
    tools = [web_search, export_to_pdf]
    
    # Create the prompt template
    prompt = PromptTemplate.from_template("""You are a helpful AI assistant with access to web search and PDF export tools.

When using the web search tool:
- Use it to find current information from the internet
- Summarize the key findings for the user

When using the PDF export tool:
- Use it to save important information for the user
- Provide a clear filename that describes the content
- The content should be well-formatted and informative

Always be helpful, accurate, and clear in your responses.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    
    # Create the agent
    agent = create_react_agent(llm, tools, prompt)
    
    # Create the agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
    )
    
    print("=" * 60)
    print("LangChain Agent with Web Search and PDF Export")
    print("=" * 60)
    print("\nAvailable commands:")
    print("  - Type your question or request")
    print("  - Type 'quit' or 'exit' to stop")
    print("\nExample queries:")
    print("  - Search for the latest news about artificial intelligence")
    print("  - Find information about Python and export it to PDF")
    print("=" * 60)
    print()
    
    # Interactive loop
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Run the agent
            response = agent_executor.invoke({"input": user_input})
            print(f"\nAgent: {response['output']}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")
            print("Please try again or type 'quit' to exit.")


if __name__ == "__main__":
    main()
