from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
from tqdm import tqdm

# === 模型載入 ===
model_path = "./Qwen2.5-7B"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True).to(device)

# === 資料集載入 ===
dataset = load_dataset("TIGER-Lab/MMLU-Pro", "default")["test"]

# 你可以先測幾題
dataset = dataset.select(range(50))  # 測前50題看看

correct, total = 0, 0

for example in tqdm(dataset):
    question = example["question"]
    options = example["options"]
    answer = example["answer"]  # e.g., 'I'
    category = example["category"]

    # 組合 Prompt
    prompt = f"題目：{question}\n選項：\n"
    for i, c in enumerate(options):
        prompt += f"{chr(65+i)}. {c}\n"
    prompt += "請回答正確的選項字母："

    # 輸入模型
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(**inputs, max_new_tokens=20)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 嘗試找出 A–Z 中的第一個出現字母
    prediction = None
    for letter in [chr(65+i) for i in range(len(options))]:
        if letter in result:
            prediction = letter
            break

    # 統計正確率
    if prediction == answer:
        correct += 1
    total += 1

print(f"✅ 評測完成，共 {total} 題，正確 {correct} 題")
print(f"🎯 MMLU-Pro 準確率：{correct / total:.2%}")