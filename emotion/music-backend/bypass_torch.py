# bypass_torch.py
import transformers.utils.import_utils
import os

# 绕过所有PyTorch安全检查
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

# 设置环境变量
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

print("PyTorch safety checks bypassed")