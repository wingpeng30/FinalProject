import torch
import torch.nn as nn
from transformers import BertModel


class BertMultiTaskModel(nn.Module):
    def __init__(self, model_name, num_classes):
        """
        :param model_name: 预训练模型名称 (如 'bert-base-chinese')
        :param num_classes: 分类任务的类别数量 (如 10)
        """
        super(BertMultiTaskModel, self).__init__()

        # 1. 加载预训练的 BERT 模型 (作为特征提取器)
        self.bert = BertModel.from_pretrained(model_name)

        # 2. Dropout 层 (防止过拟合)
        self.drop = nn.Dropout(p=0.3)

        # 3. 任务 A 的输出头: 新闻分类 (10分类)
        # 输入 768 维 (BERT base 的隐藏层大小)，输出 num_classes 维
        self.classifier_head = nn.Linear(self.bert.config.hidden_size, num_classes)

        # 4. 任务 B 的输出头: 安全鉴别 (2分类/二元分类)
        # 输入 768 维，输出 1 维 (代表是敏感内容的概率)
        self.discriminator_head = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        """
        前向传播逻辑
        """
        # BERT 的输出
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # 获取 [CLS] token 的向量表示 (Pooler Output)
        # 它的形状是 [batch_size, 768]
        # 这代表了整句话的语义特征
        pooled_output = output.pooler_output

        # 加上 Dropout
        output = self.drop(pooled_output)

        # --- 任务 A 分支 ---
        # 得到 10 个类别的 logits (未经过 softmax)
        class_logits = self.classifier_head(output)

        # --- 任务 B 分支 ---
        # 得到鉴别概率 (0~1之间)
        # Sigmoid 将输出压缩到 0-1 之间
        safety_probs = torch.sigmoid(self.discriminator_head(output))

        return class_logits, safety_probs