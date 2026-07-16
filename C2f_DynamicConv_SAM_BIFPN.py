import warnings
warnings.filterwarnings('ignore')

from ultralytics import YOLO

import torch, gc
if __name__ == '__main__':
    model = YOLO('E:/ultralytics-main/ultralytics/cfg/models/v8/my/my_yolov8-C2f-DynamicConv.yaml')
    
    # model.load('E:/ultralytics-main/runs/obb/train/weights/best.pt') # loading pretrain weights
    model.train(data='DIOR.yaml',
                cache=False,
                imgsz=800,
                close_mosaic=10,
                epochs=1,
                batch=16,
                #close_mosaic=10,
                #amp=True, # close amp
                workers=4,
                optimizer='SGD', # using SGD
                #resume='last.pt', # last.pt path
                #patience=0
                #project='/runs/EfficientFormerV2',
                #name='EfficientFormerV2',
                )

gc.collect()
torch.cuda.empty_cache()
