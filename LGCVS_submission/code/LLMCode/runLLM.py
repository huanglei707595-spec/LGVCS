
from modelscope import AutoModelForCausalLM,AutoTokenizer


tokenizer=AutoTokenizer.from_pretrained("../output_qwen", trust_remote_code=True)
model=AutoModelForCausalLM.from_pretrained(
    "../output_qwen",
    device_map="auto",
    trust_remote_code=True,
).eval()
while True:
    question=input("user:")
    response,history=model.chat(tokenizer,question,history=None)
    print(response)