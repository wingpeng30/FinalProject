import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sklearn.preprocessing import LabelEncoder
import os

# ==========================================
# 1. 基础配置 (请修改这里的文件名)
# ==========================================
# 假设你的文件都在当前目录下
TRAIN_FILE = 'cnews.train.txt'
VAL_FILE = 'cnews.val.txt'
TEST_FILE = 'cnews.test.txt'

MODEL_NAME = 'bert-base-chinese'
MAX_LEN = 256  # 文本最大长度
BATCH_SIZE = 16  # 批次大小 (3070Ti 8G显存推荐16或32)

print(f"正在加载分词器: {MODEL_NAME} ...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


# ==========================================
# 2. 定义读取与清洗函数
# ==========================================
def load_data_from_txt(file_path):
    """
    读取 txt 文件，进行列名赋予和类别映射
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")

    # 读取 TXT，指定分隔符为 \t (Tab)，并且没有表头 (header=None)
    # names=['label', 'content'] 手动指定列名
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'content'])

    # 简单的去空处理（防止有空行报错）
    df.dropna(subset=['content', 'label'], inplace=True)

    # --- 类别映射 (根据毕设要求) ---
    mapping = {
        '时政': '军事',  # 强行映射
        '家居': '汽车',  # 强行映射
        '时尚': '其他',
        '股票': '财经',
        '彩票': '其他',
        '社会': '其他',
        '星座': '其他'
        # 原有的 '财经', '体育' 等保持不变
    }

    # 如果 label 在映射表里就替换，不在就保持原样
    df['label'] = df['label'].map(lambda x: mapping.get(x, x))

    # --- 添加鉴别任务标签 ---
    # 目前默认所有数据都是“安全”的 (0)
    # 后续如果有敏感数据，需手动标记为 1
    if 'safety_label' not in df.columns:
        df['safety_label'] = 0.0

    return df


# ==========================================
# 3. 加载三个数据集
# ==========================================
print("正在读取 train, val, test 文件...")
train_df = load_data_from_txt(TRAIN_FILE)
val_df = load_data_from_txt(VAL_FILE)
test_df = load_data_from_txt(TEST_FILE)

print(f"加载完成 -> 训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")

# ==========================================
# 4. 标签数字化 (Label Encoding) - 关键步骤
# ==========================================
label_encoder = LabelEncoder()

# 【重要】只根据“训练集”来生成字典
# 这样保证了 0 永远代表同一个类别，哪怕测试集里某些类别缺失也不会乱
label_encoder.fit(train_df['label'])

# 将转换应用到三个数据集
# 如果测试集里出现了训练集没见过的类别，这里会报错，这正好帮我们检查数据质量
train_df['label_id'] = label_encoder.transform(train_df['label'])
val_df['label_id'] = label_encoder.transform(val_df['label'])
test_df['label_id'] = label_encoder.transform(test_df['label'])

# 生成并打印映射关系 (做可视化界面时要用！)
label_map = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
print("\n=== 类别 ID 映射表 (请截图或复制保存) ===")
print(label_map)
print("========================================\n")


# ==========================================
# 5. 定义 PyTorch Dataset 类
# ==========================================
class NewsDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 获取第 index 行数据
        row = self.data.iloc[index]

        text = str(row['content'])
        label = int(row['label_id'])
        safety_label = float(row['safety_label'])

        # BERT 编码
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',  # 填充到 max_len
            truncation=True,  # 截断
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'safety_labels': torch.tensor(safety_label, dtype=torch.float)
        }


# ==========================================
# 6. 创建 DataLoader
# ==========================================
def create_data_loader(df, tokenizer, max_len, batch_size):
    ds = NewsDataset(df, tokenizer, max_len)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=0,  # Windows 下建议设为 0 避免多进程报错
        shuffle=(df is train_df)  # 只有训练集需要打乱，验证/测试集不需要
    )


train_loader = create_data_loader(train_df, tokenizer, MAX_LEN, BATCH_SIZE)
val_loader = create_data_loader(val_df, tokenizer, MAX_LEN, BATCH_SIZE)
test_loader = create_data_loader(test_df, tokenizer, MAX_LEN, BATCH_SIZE)

# ==========================================
# 7. 自测代码 (直接运行此文件时执行)
# ==========================================
if __name__ == '__main__':
    print("正在测试数据加载器...")
    sample_batch = next(iter(train_loader))

    print("\n[测试成功]")
    print(f"Input IDs 尺寸: {sample_batch['input_ids'].shape} (预期: [{BATCH_SIZE}, {MAX_LEN}])")
    print(f"Labels 尺寸:    {sample_batch['labels'].shape} (预期: [{BATCH_SIZE}])")
    print("第一条新闻文本:", sample_batch['text'][0][:30] + "...")
    print("对应的标签 ID:", sample_batch['labels'][0].item())