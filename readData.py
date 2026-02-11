import pandas as pd
#
# # 假设你的文件路径是 'train.jsonl'
# # lines=True 是关键参数，告诉 pandas 每一行是一个对象
# df = pd.read_json('E:\FinalProject\THUCNews.jsonl', lines=True)
#
# # 1. 查看前5行数据
# print("=== 前5行数据 ===")
# print(df.head())
#
# # 2. 查看总共有多少条数据
# print(f"\n=== 数据总量: {len(df)} 条 ===")
#
# # 3. 查看有哪些列（关键步骤！）
# # 你需要确认哪一列是新闻内容（比如叫 'content', 'text', 'title'）
# # 哪一列是分类标签（比如叫 'label', 'category'）
# print("\n=== 列名列表 ===")
# print(df.columns)
#
# # 4. 统计一下各类别的数量（看看数据平不平衡）
# # 假设标签列的名字叫 'label'，如果不是，请换成实际的名字
# if 'label' in df.columns:
#     print("\n=== 类别分布情况 ===")
#     print(df['label'].value_counts())

# 你的txt文件路径
file_path = 'cnews.train.txt'

print(f"正在读取文件: {file_path} ...\n")

# 只读取前 5 行
with open(file_path, 'r', encoding='utf-8') as f:
    for i in range(5):
        line = f.readline()
        #使用 repr() 可以把隐藏的符号（比如 \t, \n）显示出来，这对你很重要！
        print(f"第 {i+1} 行: {repr(line)}")