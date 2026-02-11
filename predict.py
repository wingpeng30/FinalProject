import torch
from transformers import BertTokenizer
import torch.nn.functional as F

# 导入你之前写好的模块
from model import BertMultiTaskModel
from data_loader import MODEL_NAME, MAX_LEN, label_map


class NewsPredictor:
    def __init__(self, model_path='best_bert_model.bin'):
        """
        初始化预测器：加载模型、分词器和标签映射
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"正在加载模型到 {self.device} ...")

        # 1. 准备 ID 转中文名称的字典
        # label_map 是 {'财经': 0, ...}，我们需要反过来变成 {0: '财经', ...}
        self.id2label = {v: k for k, v in label_map.items()}
        num_classes = len(self.id2label)

        # 2. 加载分词器
        self.tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

        # 3. 加载模型结构
        self.model = BertMultiTaskModel(MODEL_NAME, num_classes)

        # 4. 加载训练好的权重
        # map_location确保即使你在GPU训练但在CPU电脑演示也能跑
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

        # 5. 设为评估模式
        self.model.to(self.device)
        self.model.eval()
        print("模型加载完成，准备就绪！")

    def predict(self, text):
        """
        核心预测函数
        输入: 新闻文本字符串
        输出: 字典 {'category': '财经', 'safety_score': 0.12, 'is_safe': True}
        """
        # --- 1. 预处理 (分词) ---
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        # --- 2. 模型推理 ---
        with torch.no_grad():
            class_logits, safety_probs = self.model(input_ids, attention_mask)

        # --- 3. 解析结果 (Post-processing) ---

        # A. 分类任务解析
        # Softmax 将 logits 变成概率分布 (比如 [0.1, 0.8, 0.1])
        probs = F.softmax(class_logits, dim=1)
        # 找到概率最大的那个 ID
        pred_idx = torch.argmax(probs, dim=1).item()
        # 获取对应的中文类别名
        pred_label = self.id2label[pred_idx]
        # 获取置信度 (模型有多大把握)
        confidence = probs[0][pred_idx].item()

        # B. 鉴别任务解析
        # safety_probs 已经是 sigmoid 后的 0~1 的数值了
        safety_score = safety_probs.item()
        # 设定阈值，一般 > 0.5 认为有风险
        # 注意：你在训练时 safety=0 是安全，safety=1 是敏感
        # 所以 score 越接近 0 越安全，越接近 1 越危险
        is_risky = safety_score > 0.5

        return {
            "text_snippet": text[:20] + "...",  # 文本摘要
            "category": pred_label,  # 预测类别
            "confidence": f"{confidence:.2%}",  # 置信度
            "safety_score": f"{safety_score:.4f}",  # 风险分
            "risk_status": "存在风险" if is_risky else "内容安全"
        }


# ==========================================
# 下面是测试代码 (直接运行此文件时执行)
# ==========================================
if __name__ == '__main__':
    # 实例化预测器
    predictor = NewsPredictor()

    print("\n" + "=" * 30)
    print("  新闻分类 AI 交互终端  ")
    print("=" * 30)
    print("输入 'q' 退出程序\n")

    while True:
        user_input = input("请输入新闻标题或正文: ")

        if user_input.lower() == 'q':
            print("再见！")
            break

        if not user_input.strip():
            continue

        # 调用预测
        result = predictor.predict(user_input)

        # 打印结果
        print("-" * 30)
        print(f"【预测类别】: {result['category']} (置信度: {result['confidence']})")
        print(f"【安全鉴别】: {result['risk_status']} (风险指数: {result['safety_score']})")
        print("-" * 30 + "\n")