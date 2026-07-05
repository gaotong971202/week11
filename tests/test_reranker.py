import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
# 引入魔搭专属的下载工具
from modelscope import snapshot_download

query = '小儿肥胖不爱运动该如何医治'
cadidates = ['孩子肥胖爱吃肉理应怎样治疗', '小儿肥胖不爱运动应怎样治效果才好', '儿童中耳炎流黄水理应如何治效果好', '孩子肥胖懒理应如何诊治', '孩童中耳炎流黄水要如何治疗']

print("1. 开始通过 ModelScope 内网高速下载模型...")
# 【关键步骤】：利用内网通道，把模型完整下载到云服务器的硬盘上
model_dir = snapshot_download('AI-ModelScope/bge-reranker-v2-m3')
print(f"模型已成功下载到本地路径: {model_dir}")

print("2. 从本地路径加载模型...")
# 注意：这里直接填刚刚下载好的本地路径 model_dir，不再填网上的模型名字！
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
model.eval()

print("3. 模型加载完毕！开始计算相似度得分...")
pairs = [[query, cadidate] for cadidate in cadidates]
with torch.no_grad():
    inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
    scores = model(**inputs, return_dict=True).logits.view(-1, ).float()
    
    print("\n【最终得分】（分数越高越相关）：")
    for i, score in enumerate(scores):
        print(f"得分: {score:.4f} | 句子: {cadidates[i]}")