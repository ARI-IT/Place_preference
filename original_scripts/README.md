# Fine-tuning YOLO on custom dataset
This folder contains scripts to fine-tune YOLO on a custom dataset, including example Terminal commands to run these scripts.

## The custom dataset
The custom dataset is assumed to have been annotated in CVAT and downloaded in the YOLO Detection format.

## The scripts
More detailed descriptions of the steps involved in these scripts are contained in the Python files, as comments and descriptions.

### Converting CVAT annotations to YOLO
`organize_CVAT_to_YOLO.py` converts a YOLO-format dataset downloaded from CVAT into the format which can be used to fine-tune a model.

### Fine-tuning a YOLO model
`fineTune_YOLO.py` fine-tunes a pre-trained YOLO model on the custom dataset.

## Summary of steps
A brief summary of steps involved in the fine-tuning.

1. Annotate dataset in CVAT and export in YOLO format.
2. Use `organize_CVAT_to_YOLO.py` to convert the dataset to the required format.
3. Select a pre-trained YOLO model (either directly from Ultralytics, or a model previously fine-tuned on a custom dataset).
4. Use `fineTune_YOLO.py` to further fine-tune the selected pre-trained model on the custom dataset.
5. The fine-tuned model will be saved as a `.pt` file.
6. Use place_preference script with the previous trained and tuned model