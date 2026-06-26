"""
Compatibility wrapper.

Các module cũ import từ app.common.config vẫn chạy được.
Config thật nằm ở app/config/config.py để giống style project OCR của bạn.
"""

from app.config.config import *  # noqa: F401,F403
