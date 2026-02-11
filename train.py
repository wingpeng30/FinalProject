import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import numpy as np
import time
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. 导入你的自定义模块
# ==========================================
# 确保 data_loader.py 和 model.py 在同一目录下
from data_loader import train_loader, val_loader, test_loader, MAX_LEN, MODEL_NAME, label_map
from model import BertMultiTaskModel

# ==========================================
# 2. 全局配置 (Hyperparameters)
# ==========================================
EPOCHS = 4  # 训练轮数 (BERT微调建议 2-4 轮)
LEARNING_RATE = 2e-5  # 学习率 (2e-5, 3e-5, 5e-5 是标准选择)
NUM_CLASSES = 10  # 你的新闻类别数量 (财经, 体育, ... 等10类)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 打印设备信息，确保你在用显卡跑
print(f"当前使用的计算设备: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"显卡型号: {torch.cuda.get_device_name(0)}")
else:
    print("警告: 正在使用 CPU 训练，速度会非常慢！")

# ==========================================
# 3. 初始化模型与核心组件
# ==========================================
# 实例化模型
model = BertMultiTaskModel(MODEL_NAME, NUM_CLASSES)
model = model.to(DEVICE)  # 搬运到 GPU

# 定义优化器 (AdamW 是 BERT 的标配)
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

# 定义学习率调度器 (Warmup)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

# 定义损失函数
# 任务1 (10分类): 使用交叉熵损失
criterion_class = nn.CrossEntropyLoss()
# 任务2 (鉴别): 使用二元交叉熵损失 (Binary Cross Entropy)
criterion_safety = nn.BCELoss()


# ==========================================
# 4. 核心功能函数
# ==========================================

def train_epoch(model, data_loader, optimizer, device, scheduler, epoch_index):
    """
    训练一个 Epoch 的逻辑
    """
    model.train()  # 开启训练模式 (启用 Dropout, BatchNorm)
    losses = []

    start_time = time.time()

    for i, batch in enumerate(data_loader):
        # 1. 数据搬运到 GPU
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["labels"].to(device)
        safety_targets = batch["safety_labels"].to(device)

        # 2. 清空梯度
        optimizer.zero_grad()

        # 3. 前向传播 (Forward)
        # model 返回两个结果：分类logits，鉴别概率
        class_logits, safety_probs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # 4. 计算损失 (Loss Calculation)
        # 任务A损失: 预测类别 vs 真实类别
        loss_class = criterion_class(class_logits, targets)

        # 任务B损失: 预测安全概率 vs 真实标签 (需要 squeeze 把维度对齐)
        loss_safety = criterion_safety(safety_probs.squeeze(), safety_targets)

        # 总损失 = 分类损失 + 权重 * 鉴别损失
        # 这里权重设为 0.5，你可以根据任务重要性调整
        loss = loss_class + 0.5 * loss_safety

        losses.append(loss.item())

        # 5. 反向传播 (Backward)
        loss.backward()

        # 6. 梯度裁剪 (防止梯度爆炸，BERT微调必备)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 7. 参数更新
        optimizer.step()
        scheduler.step()

        # 打印日志 (每 50 个 batch 打印一次)
        if (i + 1) % 50 == 0:
            print(f"  Epoch {epoch_index + 1} | Batch {i + 1}/{len(data_loader)} | Loss: {loss.item():.4f}")

    avg_loss = np.mean(losses)
    print(f"  Epoch {epoch_index + 1} 耗时: {time.time() - start_time:.0f}秒 | 平均 Loss: {avg_loss:.4f}")
    return avg_loss


def eval_model(model, data_loader, device):
    """
    验证集评估逻辑 (只计算准确率和Loss)
    """
    model.eval()  # 开启评估模式 (关闭 Dropout)
    losses = []
    preds_list = []
    targets_list = []

    with torch.no_grad():  # 不计算梯度，节省显存
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            safety_targets = batch["safety_labels"].to(device)

            class_logits, safety_probs = model(input_ids, attention_mask)

            # 计算 Loss
            loss_class = criterion_class(class_logits, targets)
            loss_safety = criterion_safety(safety_probs.squeeze(), safety_targets)
            loss = loss_class + 0.5 * loss_safety
            losses.append(loss.item())

            # 获取分类预测结果 (取概率最大的那个类别ID)
            _, preds = torch.max(class_logits, dim=1)

            preds_list.extend(preds.cpu().numpy())
            targets_list.extend(targets.cpu().numpy())

    # 计算准确率
    accuracy = accuracy_score(targets_list, preds_list)
    return np.mean(losses), accuracy


def test_model_report(model, data_loader, device, label_map):
    """
    测试集最终评估 (输出详细的分类报告)
    """
    print("\n正在在测试集上进行最终评估...")
    model.eval()
    preds_list = []
    targets_list = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            class_logits, _ = model(input_ids, attention_mask)
            _, preds = torch.max(class_logits, dim=1)

            preds_list.extend(preds.cpu().numpy())
            targets_list.extend(targets.cpu().numpy())

    # 获取类别名称列表 (按照ID顺序 0, 1, 2...)
    # label_map 是 {'财经': 0, '体育': 1 ...}
    # 我们需要反转它变成 {0: '财经', 1: '体育'}
    id2label = {v: k for k, v in label_map.items()}
    target_names = [id2label[i] for i in range(len(id2label))]

    # 生成 sklearn 的分类报告
    report = classification_report(targets_list, preds_list, target_names=target_names, digits=4)
    print("=" * 60)
    print("测试集分类性能报告")
    print("=" * 60)
    print(report)
    return accuracy_score(targets_list, preds_list)


# ==========================================
# 5. 主程序入口
# ==========================================
if __name__ == '__main__':
    print(f"开始训练，共 {EPOCHS} 轮...")
    print("-" * 60)

    best_accuracy = 0

    for epoch in range(EPOCHS):
        # 1. 训练
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE, scheduler, epoch)

        # 2. 验证
        val_loss, val_acc = eval_model(model, val_loader, DEVICE)
        print(f"  验证集 | Loss: {val_loss:.4f} | Accuracy: {val_acc:.4f}")

        # 3. 保存最佳模型
        if val_acc > best_accuracy:
            print(f"  >>> 准确率提升 ({best_accuracy:.4f} -> {val_acc:.4f})，正在保存模型...")
            torch.save(model.state_dict(), 'best_bert_model.bin')
            best_accuracy = val_acc

        print("-" * 60)

    print("\n训练结束！")
    print(f"最佳验证集准确率: {best_accuracy:.4f}")

    # 4. 加载最佳模型并在测试集上跑最终报告
    print("\n加载最佳模型进行最终测试...")
    model.load_state_dict(torch.load('best_bert_model.bin'))
    test_acc = test_model_report(model, test_loader, DEVICE, label_map)