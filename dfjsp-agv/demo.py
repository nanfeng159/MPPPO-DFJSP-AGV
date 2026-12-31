import pandas as pd
import json

# 加载 Excel 文件
excel_path = r"C:\Users\qhk\Desktop\data.xlsx"  # 替换为你的 Excel 文件路径
output_path = "./output.json"  # 替换为你希望保存的 JSON 文件路径

# 读取 Excel 文件
df = pd.read_excel(excel_path)

# 定义函数，将每一行数据格式化为指定的 JSON 格式
def format_row(row):
    return {
       "时间范围": [row["实际开始时间"], row["实际结束时间"]],
        "零件": row["作业"],
        "所在工序": row["工序"],
        "所在设备": row["加工设备"],
        "IsProcessed": row["是否加工完成"]
    }

# 将 DataFrame 每一行转换为目标格式
info_list = [format_row(row) for _, row in df.iterrows()]

# 构建 JSON 数据
json_data = {"infoList": info_list}

# 保存为 JSON 文件
with open(output_path, "w", encoding="utf-8") as f:
    # json.dump(json_data, f, ensure_ascii=False, indent=4)  # 显示中文
    json.dump(json_data, f, indent=4)

print(f"JSON 文件已保存到: {output_path}")
