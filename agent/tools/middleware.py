from langchain.agents.middleware import wrap_tool_call
from typing import Callable
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from utils.logger_handler import logger
from langchain.agents.middleware import before_model, dynamic_prompt, ModelRequest
from langchain.agents import AgentState
from langgraph.runtime import Runtime
from utils.prompt_loader import load_system_prompts, load_report_prompts


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    logger.info(f"[research tool] 执行工具：{request.tool_call['name']}")
    logger.info(f"[research tool] 传入参数：{request.tool_call['args']}")
    try:
        result = handler(request)
        logger.info(f"[research tool] 工具 {request.tool_call['name']} 调用成功")
        return result
    except Exception as e:
        logger.error(f"工具 {request.tool_call['name']} 调用失败，原因：{str(e)}")
        raise e


@before_model
def log_before_model(
    state: AgentState,
    runtime: Runtime
):
    logger.info(f"[log_before_model] 即将调用模型，带有 {len(state['messages'])} 条消息。")
    logger.debug(f"[log_before_model] {type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")
    return None


@dynamic_prompt
def research_prompt_switch(request: ModelRequest):
    """根据任务类型动态切换提示词"""
    context = request.runtime.context
    task_type = context.get("task_type", "general")

    if task_type == "literature_review":
        from utils.prompt_loader import load_literature_review_prompts
        return load_literature_review_prompts()
    elif task_type == "code_generation":
        from utils.prompt_loader import load_code_generation_prompts
        return load_code_generation_prompts()
    elif task_type == "research_direction":
        return load_report_prompts()

    return load_system_prompts()