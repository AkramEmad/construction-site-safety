#!/usr/bin/env python3
"""
Script to check and fix YOLO dataset structure
"""
import os
from pathlib import Path

DATASET_PATH = "ppe_dataset"

def check_labels_format(label_file):
    """Check if label file has correct YOLO format"""
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        for line_num, line in enumerate(lines, 1):
            parts = line.strip().split()
            if len(parts) != 5:
                print(f"  ❌ Line {line_num}: Expected 5 values, got {len(parts)}")
                return False
            
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            # Check if values are in range [0, 1]
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                    0 <= width <= 1 and 0 <= height <= 1):
                print(f"  ❌ Line {line_num}: Values not in range [0, 1]")
                print(f"     x_center={x_center}, y_center={y_center}, width={width}, height={height}")
                return False
            
            # Check if class_id is valid (0-9)
            if not (0 <= class_id <= 9):
                print(f"  ❌ Line {line_num}: Class ID {class_id} not in range [0, 9]")
                return False
        
        return True
    except Exception as e:
        print(f"  ❌ Error reading file: {e}")
        return False

def check_dataset_structure():
    """Check dataset structure"""
    print("=" * 60)
    print("فحص بنية البيانات / Checking Dataset Structure")
    print("=" * 60)
    
    train_images = Path(DATASET_PATH) / "train" / "images"
    train_labels = Path(DATASET_PATH) / "train" / "labels"
    test_images = Path(DATASET_PATH) / "test" / "images"
    test_labels = Path(DATASET_PATH) / "test" / "labels"
    
    # Check directories
    print("\n1. فحص المجلدات / Checking Directories:")
    print(f"   train/images: {'✅ موجود' if train_images.exists() else '❌ غير موجود'}")
    print(f"   train/labels: {'✅ موجود' if train_labels.exists() else '❌ غير موجود'}")
    print(f"   test/images:  {'✅ موجود' if test_images.exists() else '❌ غير موجود'}")
    print(f"   test/labels:  {'✅ موجود' if test_labels.exists() else '❌ غير موجود'}")
    
    # Count files
    print("\n2. عدد الملفات / File Counts:")
    train_img_count = len(list(train_images.glob("*.jpg"))) if train_images.exists() else 0
    train_label_count = len(list(train_labels.glob("*.txt"))) if train_labels.exists() else 0
    test_img_count = len(list(test_images.glob("*.jpg"))) if test_images.exists() else 0
    test_label_count = len(list(test_labels.glob("*.txt"))) if test_labels.exists() else 0
    
    print(f"   train/images: {train_img_count}")
    print(f"   train/labels: {train_label_count}")
    print(f"   test/images:  {test_img_count}")
    print(f"   test/labels:  {test_label_count}")
    
    # Check matching
    print("\n3. فحص التطابق / Checking Matches:")
    if train_images.exists() and train_labels.exists():
        train_matches = 0
        for img_file in train_images.glob("*.jpg"):
            label_file = train_labels / f"{img_file.stem}.txt"
            if label_file.exists():
                train_matches += 1
        print(f"   train: {train_matches}/{train_img_count} images have labels")
    
    if test_images.exists() and test_labels.exists():
        test_matches = 0
        for img_file in test_images.glob("*.jpg"):
            label_file = test_labels / f"{img_file.stem}.txt"
            if test_labels.exists() and label_file.exists():
                test_matches += 1
        print(f"   test:  {test_matches}/{test_img_count} images have labels")
    
    # Check label format
    print("\n4. فحص صيغة الـ Labels / Checking Label Format:")
    if test_labels.exists():
        sample_labels = list(test_labels.glob("*.txt"))[:5]
        for label_file in sample_labels:
            print(f"\n   Checking {label_file.name}:")
            if check_labels_format(label_file):
                print(f"   ✅ Format is correct")
            else:
                print(f"   ❌ Format has errors")
    
    # Summary
    print("\n" + "=" * 60)
    print("الملخص / Summary:")
    print("=" * 60)
    
    if train_label_count == 0:
        print("⚠️  تحذير: لا توجد labels في train!")
        print("⚠️  Warning: No labels found in train!")
        print("\n💡 الحل / Solution:")
        print("   يجب إنشاء labels لصور التدريب")
        print("   You need to create labels for training images")
    elif train_label_count < train_img_count:
        print(f"⚠️  تحذير: {train_img_count - train_label_count} صور بدون labels")
        print(f"⚠️  Warning: {train_img_count - train_label_count} images without labels")
    else:
        print("✅ جميع الصور لها labels")
        print("✅ All images have labels")

if __name__ == "__main__":
    check_dataset_structure()

