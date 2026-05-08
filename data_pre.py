import os
import pandas as pd
import numpy as np

def sort_country_data_by_year_week(data_dir='country_data'):
    """
    对country_data目录下的每个CSV文件按照ISO_YEAR和ISO_WEEK从小到大排序
    
    参数:
    data_dir (str): 包含CSV文件的目录路径，默认为'country_data'
    """
    # 获取目录下所有的CSV文件
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    for csv_file in csv_files:
        file_path = os.path.join(data_dir, csv_file)
        
        # 读取CSV文件
        df = pd.read_csv(file_path,keep_default_na=False)
        
        # 检查是否有必要的列
        if 'ISO_YEAR' in df.columns and 'ISO_WEEK' in df.columns:
            # 按照ISO_YEAR和ISO_WEEK进行排序，保留NaN值
            df_sorted = df.sort_values(by=['ISO_YEAR', 'ISO_WEEK'], 
                                      ascending=[True, True], 
                                      na_position='last')  # 确保NaN值被保留并放在最后
            
            # 将排序后的数据写回原文件
            df_sorted.to_csv(file_path, index=False)
            print(f"已对 {file_path} 进行排序")
        else:
            print(f"{file_path} 缺少必要的列 ISO_YEAR 或 ISO_WEEK")

def split_country_data_by_year(
    workspace: str,
    before_threshold: int = 2020,
    after_threshold: int = 2021,
    source_subdir: str = "country_data",
    before_subdir: str = "before2020",
    after_subdir: str = "after2021"
):
    """
    按年份阈值分割国家数据CSV文件
    
    参数:
    workspace -- 工作空间根目录路径 (e.g., "e:/Code/hybrid-ARIMA-LSTM-model-master")
    before_threshold -- 保留小于该年份的数据 (默认: 2020)
    after_threshold -- 保留大于该年份的数据 (默认: 2021)
    source_subdir -- 源CSV文件所在子目录 (默认: "country_data")
    before_subdir -- 存储早期数据的子目录名 (默认: "before2020")
    after_subdir -- 存储后期数据的子目录名 (默认: "after2021")
    
    功能:
    1. 自动创建目标目录（如不存在）
    2. 严格处理ISO_YEAR列数据
    3. 保持原始数据顺序和文件结构
    4. 跳过无效数据行和缺失关键列的文件
    """
    import os
    import csv
    
    # 构建完整路径
    source_dir = os.path.join(workspace, source_subdir)
    before_dir = os.path.join(workspace, before_subdir)
    after_dir = os.path.join(workspace, after_subdir)
    
    # 验证源目录存在性
    if not os.path.isdir(source_dir):
        raise NotADirectoryError(f"源目录不存在: {source_dir}")
    
    # 创建目标目录
    os.makedirs(before_dir, exist_ok=True)
    os.makedirs(after_dir, exist_ok=True)
    
    # 处理计数器
    processed_files = 0
    skipped_files = 0
    
    # 遍历CSV文件
    for filename in os.listdir(source_dir):
        if not filename.lower().endswith('.csv'):
            continue
            
        source_path = os.path.join(source_dir, filename)
        before_path = os.path.join(before_dir, filename)
        after_path = os.path.join(after_dir, filename)
        
        try:
            # 读取CSV数据
            with open(source_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader)
                
                # 验证关键列存在
                if "ISO_YEAR" not in header:
                    skipped_files += 1
                    continue
                year_idx = header.index("ISO_YEAR")
                
                # 分离数据
                before_data, after_data = [], []
                valid_data_found = False
                
                for row in reader:
                    try:
                        year = int(float(row[year_idx]))  # 兼容科学计数法/小数
                        if year < before_threshold:
                            before_data.append(row)
                        elif year > after_threshold:
                            after_data.append(row)
                        valid_data_found = True
                    except (ValueError, TypeError, IndexError):
                        continue  # 跳过无效数据行
            
            # 保存有效数据
            if before_data:
                with open(before_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(before_data)
                    
            if after_data:
                with open(after_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(after_data)
                    
            if before_data or after_data:
                processed_files += 1
                
        except Exception as e:
            print(f"处理 {filename} 时出错: {str(e)}")
            skipped_files += 1
    
    return {
        "processed": processed_files,
        "skipped": skipped_files,
        "before_dir": before_dir,
        "after_dir": after_dir
    }

if __name__ == '__main__':
    #sort_country_data_by_year_week() # 按照年份和周进行排序
    result = split_country_data_by_year(
        workspace=r"e:\Code\hybrid-ARIMA-LSTM-model-master"
    )
    print(f"处理完成! 成功: {result['processed']}个文件, 跳过: {result['skipped']}个文件")
    print(f"早期数据保存至: {result['before_dir']}")
    print(f"后期数据保存至: {result['after_dir']}")