from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (
    rag_summarize,
    search_arxiv,
    explain_concept,
    suggest_research_direction,
    generate_code_template,
    generate_visualization,
    write_literature_review
)
from agent.tools.middleware import monitor_tool, log_before_model, research_prompt_switch


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize,
                search_arxiv,
                explain_concept,
                suggest_research_direction,
                generate_code_template,
                generate_visualization,
                write_literature_review
            ],
            middleware=[monitor_tool, log_before_model, research_prompt_switch]
        )

    def execute_stream(self, query: str):
        input_dict = {
            "messages": [
                {"role": "user", "content": query}
            ]
        }

        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"task_type": "general"}):
            lastest_message = chunk["messages"][-1]
            if lastest_message.content:
                yield lastest_message.content.strip() + "\n"


if __name__ == "__main__":
    agent = ReactAgent()

    for chunk in agent.execute_stream("请解释一下什么是注意力机制"):
        print(chunk, end="", flush=True)