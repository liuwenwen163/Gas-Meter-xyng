from ultralytics import YOLO
import os
import argparse

def train_model(data_path, epochs=100, batch_size=16, device=0):
    """
    YOLOv8 训练脚本
    :param data_path: 数据集配置文件路径 (dataset.yaml)
    :param epochs: 训练轮数
    :param device: GPU设备ID
    """
    print(f"Starting training with data: {data_path}")
    
    # 加载预训练模型 (推荐使用 medium 版本平衡速度精度)
    model = YOLO('yolov8m.pt') 
    
    # 训练参数配置
    # mosaic=1.0: 开启马赛克增强，拼接4张图，提升小目标和局部识别能力
    # scale=0.5: 随机缩放，模拟不同拍摄距离
    # degrees=15: 随机旋转 +/- 15度
    # fliplr=0.0: 关闭左右翻转（因为文字镜像后无法识别，燃气表布局不对称）
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        device=device,
        mosaic=1.0, 
        scale=0.5,
        degrees=15.0,
        fliplr=0.0, 
        project='runs/detect',
        name='gas_meter_v1',
        exist_ok=True
    )
    
    print("Training completed.")
    print(f"Best model saved at: {results.save_dir}/weights/best.pt")
    return results.save_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='dataset.yaml', help='Path to dataset.yaml')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        # 如果没有yaml文件，自动生成一个示例
        print(f"Dataset config {args.data} not found. Creating a template...")
        with open(args.data, 'w') as f:
            f.write("""
path: ./gas_meter_dataset  # dataset root dir
train: images/train  # train images (relative to 'path') 
val: images/val  # val images (relative to 'path') 
test:  # test images (optional)

# Classes
names:
  0: meter_body
  1: brand_logo
  2: counter_window
  3: lcd_screen
  4: serial_number
  5: anti_theft_seal
  6: watermark
""")
        print(f"Created template {args.data}. Please configure your dataset path.")
    else:
        train_model(args.data, args.epochs, args.batch)
