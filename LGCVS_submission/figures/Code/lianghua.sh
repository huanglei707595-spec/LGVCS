MODEL="../Model/Model17" # Set the path if you do not want to load from huggingface directly
# ATTENTION: specify the path to your training data, which should be a json file consisting of a list of conversations.
# See the section for finetuning in README for more information.
DATA="../TrainData/trainData17.json"

python run_gptq.py \
  --model_name_or_path $MODEL \
  --data_path $DATA \
  --out_path ../lianghuaModel\
  --bits 4