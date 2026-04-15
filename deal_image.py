import os
from PIL import Image, ImageOps
from pathlib import Path

def preprocess_images(src_dir, dest_dir):
    src_path = Path(src_dir)
    dest_path = Path(dest_dir)

    # 支持的图片格式
    extensions = {'.png', '.jpg', '.jpeg'}

    print(f">>> 开始处理图片: {src_path} -> {dest_path}")

    for root, dirs, files in os.walk(src_path):
        for file in files:
            if Path(file).suffix.lower() in extensions:
                # 1. 构造原始路径和目标路径
                rel_path = Path(root).relative_to(src_path)
                target_folder = dest_path / rel_path
                target_folder.mkdir(parents=True, exist_ok=True)
                
                img_path = Path(root) / file
                save_path = target_folder / file

                # 2. 处理图片
                with Image.open(img_path) as img:
                    # 转为灰度图
                    img = img.convert('L')
                    
                    # --- 重要：检查并反转颜色 ---
                    # 统计像素，如果背景（边缘）较亮，则判定为白底黑字，进行反转
                    # 也可以根据你的实际情况强制反转：img = ImageOps.invert(img)
                    if np.mean(np.array(img)[:10, :10]) > 127: 
                        img = ImageOps.invert(img)

                    # 3. 缩放
                    # 使用 LANCZOS 滤镜保证缩放后的图像质量（减少锯齿）
                    img = img.resize((28, 28), Image.Resampling.LANCZOS)

                    # 4. 保存
                    img.save(save_path)

    print(">>> 预处理完成！所有图片已转换为 28x28 的黑底白字格式。")

if __name__ == "__main__":
    import numpy as np
    # 建议把处理后的图片放到新文件夹，防止弄坏原图
    preprocess_images('./input/cnn/validation_dataset', './input/cnn/val_28x28')