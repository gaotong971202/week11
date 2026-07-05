# ==========================================
# 1. 环境与库准备（注意：环境变量必须放在最前面！）
# ==========================================
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
# 引入魔搭专属的高速下载工具
from modelscope import snapshot_download

def test_mlm_accuracy(model_name, test_sentences):
    # ==========================================
    # 2. 从 ModelScope 内网高速下载并本地加载
    # ==========================================
    print(f"1. 开始通过 ModelScope 内网下载/检查模型: {model_name}...")
    # 走阿里云内网通道，几秒钟就能下完，绝不超时
    model_dir = snapshot_download(model_name)
    print(f"模型已准备就绪，本地路径为: {model_dir}")

    # 从刚刚下载好的本地路径 model_dir 加载字典和大脑（变成纯单机读取，100%不报错）
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMaskedLM.from_pretrained(model_dir)
    
    # ==========================================
    # 3. 开启 RTX 4090 显卡加速 (CUDA)
    # ==========================================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)  # 把模型搬到显卡上
    print(f"当前使用的计算设备是: 🚀 {device.upper()} 🚀")
    
    model.eval()  # 考试模式

    top1_correct = 0
    top5_correct = 0
    total = len(test_sentences)

    print(f"\n开始测试模型\n" + "-" * 30)

    for sentence, target_word in test_sentences:
        # 构造带 [MASK] 的输入并转换为数字 ID
        masked_sentence = sentence.replace(target_word, tokenizer.mask_token)
        inputs = tokenizer(masked_sentence, return_tensors="pt")

        # 【关键修改】：把输入数据也搬到显卡上，必须和模型在同一个设备，否则会报错！
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 获取目标词的标准答案 token ID
        target_id = tokenizer.convert_tokens_to_ids(target_word.lower() if "uncased" in model_name else target_word)

        # 推理过程（不计算梯度，省显存）
        with torch.no_grad():
            outputs = model(**inputs)  # 模型做题
            logits = outputs.logits  

        # 找到 [MASK] 所在的位置（列号）
        mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

        # 把 [MASK] 位置对应的打分单独拿出来
        mask_token_logits = logits[0, mask_token_index, :]

        # 挑出分数最高的 5 个词的 ID
        top_5_indices = torch.topk(mask_token_logits, 5, dim=1).indices[0].tolist()

        # 解码还原为人类看得懂的汉字
        print('[MASK]位置的前5个候选为： ', [tokenizer.decode(item) for item in top_5_indices])
        
        # 统计准确率
        if target_id == top_5_indices[0]:
            top1_correct += 1
        if target_id in top_5_indices:
            top5_correct += 1

        # 打印部分结果
        predicted_word = tokenizer.decode([top_5_indices[0]])
        print(f"原句: {sentence}")
        print(f"目标词: {target_word} | 预测词: {predicted_word} | 是否命中Top5: {target_id in top_5_indices}")
        print("-" * 20)

    print(f"\n测试完成!")
    print(f"Top-1 Accuracy: {top1_correct / total:.2%}")
    print(f"Top-5 Accuracy: {top5_correct / total:.2%}")


# --- 测试用例 ---
test_data = [
    ("下雪了，天空飘着雪花。" , '花'),
    ("北京天安门是一座伟大的建筑" , '京')
]

# 【关键修改】：将模型名字修改为 ModelScope 上的规范 ID
test_mlm_accuracy("AI-ModelScope/bert-base-chinese", test_data)