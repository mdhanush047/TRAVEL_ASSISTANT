from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

print("Loading Dataset...")

dataset = load_dataset(
    "json",
    data_files="train.jsonl"
)["train"]

def format_example(example):
    return {
        "text": f"Instruction: {example['instruction']}\n"
                f"Input: {example['input']}\n"
                f"Output: {example['output']}"
    }

dataset = dataset.map(format_example)

print("Loading Model...")

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("Applying LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    logging_steps=10,
    save_strategy="epoch"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args
)

print("Training Started...")

trainer.train()

print("Training Finished!")

model.save_pretrained("./output")
tokenizer.save_pretrained("./output")