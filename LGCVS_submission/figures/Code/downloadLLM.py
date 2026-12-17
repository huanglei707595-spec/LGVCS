from modelscope.hub.snapshot_download import snapshot_download

model_dir=snapshot_download('Qwen/Qwen-1_8B-Chat',cache_dir='/home/simplexity/lc/LLM/qwen1_8')