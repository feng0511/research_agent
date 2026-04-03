"""
知识库更新脚本
支持从 arXiv API 检索论文和本地 PDF 增量入库
"""
import os
import requests
import hashlib
from typing import List, Optional
from langchain_core.documents import Document
from rag.vector_store import VectorStoreService
from utils.logger_handler import logger
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex


ARXIV_API_URL = "http://export.arxiv.org/api/query"


def get_arxiv_paper_details(arxiv_id: str) -> Optional[dict]:
    """获取单篇 arXiv 论文详情"""
    try:
        params = {"id_list": arxiv_id}
        response = requests.get(ARXIV_API_URL, params=params, timeout=30)
        response.raise_for_status()

        lines = response.text.split("\n")
        paper = {"id": arxiv_id, "title": "", "authors": [], "abstract": "", "categories": []}

        in_entry = False
        for line in lines:
            line = line.strip()
            if line.startswith("<entry>"):
                in_entry = True
            elif line.startswith("</entry>"):
                in_entry = False
            elif in_entry:
                if line.startswith("<title>"):
                    paper["title"] = line.replace("<title>", "").replace("</title>", "").strip()
                elif line.startswith("<summary>"):
                    paper["abstract"] = line.replace("<summary>", "").replace("</summary>", "").strip()
                elif line.startswith("<author>"):
                    pass
                elif line.startswith("<name>"):
                    paper["authors"].append(line.replace("<name>", "").replace("</name>", "").strip())
                elif line.startswith("<category term="):
                    term = line.split('term="')[1].split('"')[0]
                    paper["categories"].append(term)

        return paper if paper["title"] else None
    except Exception as e:
        logger.error(f"[get_arxiv_paper_details] 获取 arXiv 论文 {arxiv_id} 失败：{str(e)}")
        return None


def search_arxiv_papers(query: str, max_results: int = 10) -> List[dict]:
    """搜索 arXiv 论文"""
    try:
        params = {
            "search_query": f"all:{query}",
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending"
        }
        response = requests.get(ARXIV_API_URL, params=params, timeout=30)
        response.raise_for_status()

        papers = []
        lines = response.text.split("\n")
        paper = {}
        in_entry = False

        for line in lines:
            line = line.strip()
            if line.startswith("<entry>"):
                in_entry = True
                paper = {}
            elif line.startswith("</entry>"):
                in_entry = False
                if paper:
                    papers.append(paper)
            elif in_entry:
                if line.startswith("<title>"):
                    paper["title"] = line.replace("<title>", "").replace("</title>", "").strip()
                elif line.startswith("<summary>"):
                    paper["abstract"] = line.replace("<summary>", "").replace("</summary>", "").strip()
                elif line.startswith("<id>"):
                    paper["id"] = line.replace("<id>", "").replace("</id>", "").strip().split("/")[-1]
                elif line.startswith("<published>"):
                    paper["published"] = line.replace("<published>", "").replace("</published>", "").strip()[:4]

        return papers
    except Exception as e:
        logger.error(f"[search_arxiv_papers] 搜索 arXiv 失败：{str(e)}")
        return []


def arxiv_to_document(paper: dict) -> Document:
    """将 arXiv 论文转换为 Document"""
    content = f"""标题：{paper.get('title', '未知')}
arXiv ID：{paper.get('id', '未知')}
摘要：{paper.get('abstract', '无摘要')}
"""
    metadata = {
        "source": f"arxiv:{paper.get('id', '')}",
        "title": paper.get('title', '未知'),
        "type": "arxiv"
    }
    return Document(page_content=content, metadata=metadata)


def update_from_arxiv(query: str, max_results: int = 10, vector_store: Optional[VectorStoreService] = None):
    """从 arXiv 搜索并添加到知识库"""
    if vector_store is None:
        vector_store = VectorStoreService()

    logger.info(f"[update_from_arxiv] 搜索 arXiv：{query}，最大结果数：{max_results}")
    papers = search_arxiv_papers(query, max_results)
    logger.info(f"[update_from_arxiv] 找到 {len(papers)} 篇论文")

    added_count = 0
    for paper in papers:
        doc = arxiv_to_document(paper)
        vector_store.vector_store.add_documents([doc])
        added_count += 1
        logger.info(f"[update_from_arxiv] 已添加：{paper.get('title', '未知')[:50]}...")

    logger.info(f"[update_from_arxiv] 完成，共添加 {added_count} 篇论文")
    return added_count


def update_from_local(vector_store: Optional[VectorStoreService] = None):
    """从本地文件更新知识库"""
    from utils.config_handler import chroma_conf
    from utils.path_tool import get_abs_path

    if vector_store is None:
        vector_store = VectorStoreService()

    def check_md5_hex(md5_for_check: str) -> bool:
        md5_file = get_abs_path(chroma_conf["md5_hex_store"])
        if not os.path.exists(md5_file):
            open(md5_file, 'w', encoding='utf-8').close()
            return False
        with open(md5_file, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                if line.strip() == md5_for_check:
                    return True
        return False

    def save_md5_hex(md5_for_check: str):
        with open(get_abs_path(chroma_conf["md5_hex_store"]), 'a', encoding='utf-8') as f:
            f.write(md5_for_check + "\n")

    def get_file_documents(read_path: str) -> List[Document]:
        if read_path.endswith("txt"):
            return txt_loader(read_path)
        if read_path.endswith("pdf"):
            return pdf_loader(read_path)
        if read_path.endswith("md"):
            return txt_loader(read_path)
        return []

    allowed_files_path: List[str] = listdir_with_allowed_type(
        get_abs_path(chroma_conf["data_path"]),
        tuple(chroma_conf["allow_knowledge_file_type"])
    )

    added_count = 0
    for path in allowed_files_path:
        md5_hex = get_file_md5_hex(path)
        if not md5_hex:
            continue
        if check_md5_hex(md5_hex):
            logger.info(f"[update_from_local] {path} 内容已经存在，跳过")
            continue
        try:
            documents: List[Document] = get_file_documents(path)
            if not documents:
                logger.warning(f"[update_from_local] {path} 内没有有效文本内容，跳过")
                continue

            split_document: List[Document] = vector_store.spliter.split_documents(documents)
            if not split_document:
                logger.warning(f"[update_from_local] {path} 分片后没有有效文本内容，跳过")
                continue

            vector_store.vector_store.add_documents(split_document)
            save_md5_hex(md5_hex)
            logger.info(f"[update_from_local] {path} 内容加载成功")
            added_count += 1
        except Exception as e:
            logger.error(f"[update_from_local] {path} 加载失败：{str(e)}", exc_info=True)
            continue

    logger.info(f"[update_from_local] 完成，共添加 {added_count} 个文件")
    return added_count


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法：")
        print("  python update_knowledge_base.py local    - 从本地文件更新")
        print("  python update_knowledge_base.py arxiv <关键词> [数量] - 从 arXiv 搜索添加")
        sys.exit(1)

    command = sys.argv[1]

    if command == "local":
        update_from_local()
    elif command == "arxiv":
        query = sys.argv[2] if len(sys.argv) > 2 else "machine learning"
        max_results = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        update_from_arxiv(query, max_results)
    else:
        print(f"未知命令：{command}")