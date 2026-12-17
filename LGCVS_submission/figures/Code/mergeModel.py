from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM

tokenizer=AutoTokenizer.from_pretrained(
    "../output_qwen10",
    trust_remote_code=True
)
tokenizer.save_pretrained("../Model/safetyDegree1Model")

model=AutoPeftModelForCausalLM.from_pretrained(
    "../output_qwen10",
    device_map="auto",
    trust_remote_code=True
).eval()

merged_model=model.merge_and_unload()
merged_model.save_pretrained("../Model/safetyDegree1Model",max_shard_size="2048MB",safe_serialization=True)