import pandas as pd
import os
import re

# 读取CSV文件，确保'NaN'字符串不被识别为缺失值
df = pd.read_csv('data.csv', keep_default_na=False)

# 按COUNTRY_AREA_TERRITORY分组
groups = df.groupby('COUNTRY_AREA_TERRITORY')

# 创建输出目录
output_dir = 'country_data'
os.makedirs(output_dir, exist_ok=True)

# 遍历每个分组
for country, group in groups:
    # 清理文件名：移除引号、替换特殊字符
    safe_filename = str(country).strip('"').replace(',', '_').replace(' ', '_')
    # 进一步清理文件名，移除其他可能的非法字符
    safe_filename = re.sub(r'[\\/*?:"<>|]', "", safe_filename)
    
    # 构建输出文件路径
    output_path = os.path.join(output_dir, f'{safe_filename}.csv')
    
    # 保存分组数据到CSV文件
    group.to_csv(output_path, index=False)

print(f"数据拆分完成！共生成 {len(groups)} 个文件，保存在 '{output_dir}' 目录中。")