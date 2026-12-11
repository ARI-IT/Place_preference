import sys
import os
import pandas as pd
import argparse
from datetime import datetime
import time
from pathlib import Path
from ultralytics import YOLO
import yaml

def main(args):
    # Save starting time to show execution time.
    starting_time = time.time()

    # Extract arguments
    model_folder = Path(args.model_folder)
    model_path = model_folder / "model.pt"
    working_output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    epochs = args.epochs
    dataset_name = args.dataset_name

    # Specify model ID for saving.
    model_save_id = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    output_name = f"yolo_{model_save_id}"

    # Create the working output directory.
    os.makedirs(working_output_dir / output_name, exist_ok=True)

    # Find all unique class names in training annotations
    class_IDs = set()

    # Set up dictionary to map class IDs to labels.
    with open(data_dir / 'data.yaml', 'r') as file:
        data = yaml.safe_load(file)

    id_to_name = data['names']

    # Loop through all label files
    for sample_subset in os.listdir(data_dir / 'labels'):
        if os.path.isdir(data_dir / 'labels' / sample_subset):
            for label_file in os.listdir(data_dir / 'labels' / sample_subset):
                if label_file.endswith('.txt'):
                    with open(data_dir / 'labels' / sample_subset / label_file, 'r') as file:
                        for line in file.readlines():
                            parts = line.split()

                            if len(parts) > 0:
                                class_id = int(parts[0])
                                class_IDs.add(class_id)  # Collect unique class IDs

        class_names = [id_to_name[id] for id in list(class_IDs)]

    print('Class names in training dataset:')

    for name in class_names:
        print(name)

    # Load a pre-trained YOLO model
    model = YOLO(str(model_path))

    # Fine-tune the model on your custom dataset
    print('\nStarting to train...\n')
    model.train(data=str(data_dir / 'data.yaml'), epochs=epochs, \
                imgsz=640, workers=2, patience=5)
    print('\nFinished training.\n')

    # Save model
    model.save(working_output_dir / output_name / 'model.pt')
    print('\nModel saved.\n')

    print('\nValidating...\n')
    metrics = model.val(workers=2)

    # Save performance metrics (copy from runtime to Drive)
    metrics_dict = {
        'mAP50-95' : [metrics.box.map],
        'mAP50' : [metrics.box.map50],
        'mAP75' : [metrics.box.map75],
        'mean recall' : [metrics.box.mr],
        'mean precision' : [metrics.box.mp]
    }

    metrics_df = pd.DataFrame.from_dict(metrics_dict)

    metrics_df.to_csv(working_output_dir / output_name / 'val_performance.csv', index=False)

    print('\nValidation metrics saved.\n')

    # Save metadata on the model.
    print('\nSaving metadata...')
    model_name = model_folder.stem

    dataset_name = Path(dataset_name).name      # Name of the dataset (base name if path).
    
    metadata = {
        "model_id" : [model_save_id],
        "loaded_model": [model_name],
        "timestamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        "dataset_name": [dataset_name]
    }

    metadata_df = pd.DataFrame.from_dict(metadata)

    metadata_df.to_csv(working_output_dir / output_name / 'metadata.csv', index=False)

    print('\nMetadata saved.')

    # Calculate the execution time.
    end_time = time.time()
    execution_time = end_time - starting_time

    print(f'\nScript executed in {execution_time:.3f} seconds.')

if __name__ == '__main__':
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Fine-tune YOLO on a custom dataset for object detection.')
    parser.add_argument('--model_folder', type=str, required=True, help='Folder in which the YOLO model which should be fine-tuned is saved as model.pt.')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the root directory containing the dataset in YOLO format.')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to fine-tune the model for.')
    parser.add_argument('--dataset_name', type=str, default='unknown', help="Name of the dataset which is used (can also be a path).")
    
    args = parser.parse_args()
    
    main(args)
