import pandas as pd

import pandas as pd

file_path = 'cnews.train.txt'

# 【关键配置】
# sep='\t': 告诉pandas是用Tab隔开的。如果是空格就改成 sep=' '
# header=None: 告诉pandas第一行就是数据，不是表头
# names=['label', 'content']: 自己给这两列起个名字
# error_bad_lines=False: 如果某一行格式坏了，直接跳过，别报错（选填）

try:
    # 尝试读取
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'content'])

    # 如果发现列反了（比如第一列全是新闻，第二列是标签），就对调一下名字：
    # names=['content', 'label']

    print("=== 读取成功！数据预览 ===")
    print(df.head())

    print("\n=== 类别分布 ===")
    print(df['label'].value_counts())

except Exception as e:
    print("读取出错，可能是编码问题或分隔符不对。")
    print(f"错误信息: {e}")
    # 如果报错 UnicodeDecodeError，尝试把 encoding='utf-8' 改成 encoding='gbk'