"""Central logging configuration for the Pharmacovigilance AI Copilot.

Provides a single ``get_logger`` entry point used across the codebase.
Logs go to both the console and specific rotating log files under ``logs/``
based on the logger's namespace:
  - 'upload' -> upload.log
  - 'vector_db' -> vector_db.log
  - 'analysis' -> analysis.log
  - 'report_generation' -> report_generation.log
  - all others -> application.log
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Keep track of initialized loggers to avoid adding handlers repeatedly
_INITIALIZED_LOGGERS: dict[str, logging.Logger] = {}

def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger with its own specific log file based on name."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Determine the file name and canonical logger name based on input name
    name_lower = name.lower()
    if name_lower in ("upload", "data_loader"):
        file_name = "upload.log"
        logger_name = "upload"
    elif name_lower in ("vector_db", "vectordb", "vector_store", "embeddings", "rag"):
        file_name = "vector_db.log"
        logger_name = "vector_db"
    elif name_lower in ("analysis", "extraction", "seriousness"):
        file_name = "analysis.log"
        logger_name = "analysis"
    elif name_lower in ("report_generation", "report"):
        file_name = "report_generation.log"
        logger_name = "report_generation"
    else:
        file_name = "application.log"
        logger_name = f"application.{name}"
        
    full_name = f"pv.{logger_name}"
    
    if full_name in _INITIALIZED_LOGGERS:
        return _INITIALIZED_LOGGERS[full_name]
        
    logger = logging.getLogger(full_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    # Check if this logger already has handlers configured
    if not logger.handlers:
        formatter = logging.Formatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
        
        # Create console handler
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)
        
        # Create rotating file handler for this specific log file
        log_file_path = _LOG_DIR / file_name
        file_handler = RotatingFileHandler(
            log_file_path, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    _INITIALIZED_LOGGERS[full_name] = logger
    return logger
