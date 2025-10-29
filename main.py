import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# === 模型載入 ===
model_name = "./Qwen2.5-7B"  # 改成你的路徑
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# === 想剪的層 ===
target_layers = [10, 11, 12, 13, 14, 15]  # 自行調整層號
prune_ratio = 0.2  # 每層剪掉20%權重（取絕對值最小的）

# === 開始剪枝 ===
for i in target_layers:
    layer = model.model.layers[i]
    
    # MLP部分
    for name, module in layer.mlp.named_modules():
        if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            tensor = module.weight.data
            threshold = tensor.abs().view(-1).quantile(prune_ratio)
            mask = tensor.abs() > threshold
            tensor.mul_(mask)
            print(f"✅ Layer {i} - {name} 剪掉 {(~mask).sum().item()} 權重")

    # 注意力部分
    for name, module in layer.self_attn.named_modules():
        if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            tensor = module.weight.data
            threshold = tensor.abs().view(-1).quantile(prune_ratio)
            mask = tensor.abs() > threshold
            tensor.mul_(mask)
            print(f"✅ Layer {i} - {name} 剪掉 {(~mask).sum().item()} 權重")

# === 儲存結果 ===
save_path = "./Qwen2.5-7B-unstructured-pruned"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"\n✅ 剪枝完成，已儲存至 {save_path}")