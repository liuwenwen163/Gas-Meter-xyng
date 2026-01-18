import os
import glob
from PIL import Image
from tqdm import tqdm

def clean_dataset(dataset_root):
    """
    数据清洗脚本
    1. 检查是否有对应的 txt 标签文件
    2. 检查图片能否打开
    3. 检查标签坐标是否越界 (normalized > 1.0)
    """
    images_dir = os.path.join(dataset_root, "images")
    labels_dir = os.path.join(dataset_root, "labels")
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, "**", ext), recursive=True))
        
    print(f"Found {len(image_files)} images.")
    
    issues = []
    
    for img_path in tqdm(image_files):
        # 1. Check Image
        try:
            with Image.open(img_path) as img:
                img.verify() # Verify file integrity
        except Exception as e:
            issues.append(f"Corrupt Image: {img_path} - {e}")
            continue
            
        # 2. Check Label
        # Construct label path: images/train/1.jpg -> labels/train/1.txt
        rel_path = os.path.relpath(img_path, images_dir)
        label_path = os.path.join(labels_dir, os.path.splitext(rel_path)[0] + ".txt")
        
        if not os.path.exists(label_path):
            issues.append(f"Missing Label: {label_path}")
            continue
            
        # 3. Check BBox
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) != 5:
                    issues.append(f"Format Error in {label_path} line {i+1}")
                    continue
                
                # YOLO format: class x_center y_center width height (normalized 0-1)
                try:
                    vals = [float(x) for x in parts[1:]]
                    if any(v < 0 or v > 1 for v in vals):
                        issues.append(f"BBox Out of Bounds in {label_path} line {i+1}: {vals}")
                except ValueError:
                    issues.append(f"Value Error in {label_path} line {i+1}")

    if issues:
        print("\nFound Issues:")
        for issue in issues:
            print(issue)
        with open("data_cleaning_report.txt", "w") as f:
            f.write("\n".join(issues))
        print("Report saved to data_cleaning_report.txt")
    else:
        print("\nDataset looks clean!")

if __name__ == "__main__":
    # 示例用法
    clean_dataset("./gas_meter_dataset")
