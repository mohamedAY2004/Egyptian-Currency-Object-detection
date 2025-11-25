# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 21:19:53 2025

@author: Mohamed
"""
import ultralytics
ultralytics.checks()

from ultralytics import YOLO
model = YOLO('yolov8s')  # load a pretrained model (recommended for training)
model.info()

model.train(
    epochs=100,                                   
    imgsz=640,                                  
    batch=16,                                    
    data="config.yaml",
    project=r"D:\models",   # where to save runs
    name="yolov8n_money_model100",# run name (creates subfolder)
    save_period=1,       # save every 1 epochs,
    patience=5,
    resume=False,
    workers=0           # number of workers for data loading
)
