from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompts] 在 yaml 配置项中没有 main_prompt_path 配置项")
        raise e

    try:
        return open(system_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_system_prompts] 解析系统提示词出错，{str(e)}")
        raise e


def load_rag_prompts():
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_prompts] 在 yaml 配置项中没有 rag_summarize_prompt_path 配置项")
        raise e

    try:
        return open(rag_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_rag_prompts] 解析 RAG 总结提示词出错，{str(e)}")
        raise e


def load_report_prompts():
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_report_prompts] 在 yaml 配置项中没有 report_prompt_path 配置项")
        raise e

    try:
        return open(report_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_report_prompts] 解析报告生成提示词出错，{str(e)}")
        raise e


def load_literature_review_prompts():
    try:
        lit_review_prompt_path = get_abs_path(prompts_conf["literature_review_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_literature_review_prompts] 在 yaml 配置项中没有 literature_review_prompt_path 配置项")
        raise e

    try:
        return open(lit_review_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_literature_review_prompts] 解析文献综述提示词出错，{str(e)}")
        raise e


def load_code_generation_prompts():
    try:
        code_gen_prompt_path = get_abs_path(prompts_conf["code_generation_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_code_generation_prompts] 在 yaml 配置项中没有 code_generation_prompt_path 配置项")
        raise e

    try:
        return open(code_gen_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_code_generation_prompts] 解析代码生成提示词出错，{str(e)}")
        raise e


if __name__ == "__main__":
    print(load_system_prompts())