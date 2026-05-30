"""日志模块"""
# 同时输出到控制台和日志文件，可视化记录各阶段状态

import logging
import os
from datetime import datetime


# 日志文件目录
_LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
)


def get_logger(name: str = "rag") -> logging.Logger:
    """获取配置好的日志器

    参数:
        name: 日志器名称

    返回:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    # 确保日志目录存在
    os.makedirs(_LOG_DIR, exist_ok=True)

    # 控制台处理器（简洁格式）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(console_fmt)

    # 文件处理器（详细格式）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(_LOG_DIR, f"import_{timestamp}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"日志文件: {log_file}")

    return logger
