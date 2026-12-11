'''
Converts an annotation dataset downloaded from CVAT (Ultralytics YOLO Detection 1.0)
into the format required to fine-tune YOLOv11 for a detection task.

The dataset is re-organized in place, i.e., in the same folder.
If a separate test dataset is split off, then it is placed in a new folder.

YOLO requires the following folder structure:
- DATASET ROOT FOLDER
- images
-- train
-- val
- labels
-- train
-- val
- data.yaml
'''

import os
import shutil
import random
from collections import defaultdict
import argparse
import yaml

def group_files_by_individual(files):
    '''Groups a list of files by individual names.'''

    files_by_individual = defaultdict(list)
    
    for file in files:
        # Extract individual name as part before first underscore.
        individual_name = file.split("_")[0]

        files_by_individual[individual_name].append(file)
    
    return files_by_individual

def split_test(all_files, data_folder, test_folder, test_size, seed):
    '''Splits off test set.'''

    random.seed(seed)
    
    os.makedirs(test_folder, exist_ok=True)
    os.makedirs(f'{test_folder}/labels', exist_ok=True)
    
    # Group training files by individual.
    files_by_individual = group_files_by_individual(all_files)

    # Initialize training and testing file lists.
    train_files = []
    test_files = []
    
    for individual, files in files_by_individual.items():
        # Determine number of test files to split off for the individual (at least 1).
        num_files_to_split = max(1, int(len(files) * test_size))
        
        files_to_split = random.sample(files, num_files_to_split)
        
        for file in files:
            if file in files_to_split:
                test_files.append(file)

                # Copy test file to test directory.
                src_path = f'{data_folder}/labels/train/{file}'

                # Check if label file exists (only if there is detection in the given image).
                if os.path.exists(src_path):
                    dest_path = f'{test_folder}/labels/{file}'
                    shutil.move(src_path, dest_path)           

            else:
                train_files.append(file)

    return train_files, test_files

def split_val(all_files, data_folder, val_size, seed):
    '''Splits off validation set.'''

    random.seed(seed)

    # Create folder for validation data.
    val_folder = f'{data_folder}/labels/val'
    os.makedirs(val_folder, exist_ok=True)

    # Group training files by individual.
    files_by_individual = group_files_by_individual(all_files)

    # Initialize training and testing file lists.
    train_files = []
    val_files = []

    for individual, files in files_by_individual.items():
        # Determine number of validation files to split off for the individual (at least 1).
        num_files_to_split = max(1, int(len(files) * val_size))
        
        files_to_split = random.sample(files, num_files_to_split)
        
        for file in files:
            if file in files_to_split:
                val_files.append(file)

                # Copy test file to test directory.
                src_path = f'{data_folder}/labels/train/{file}'

                # Check if label file exists (only if there is detection in the given image).
                if os.path.exists(src_path):
                    dest_path = f'{val_folder}/{file}'
                    shutil.move(src_path, dest_path)

                else:
                    print(f'Label does not exist: {src_path}')           

            else:
                train_files.append(file)

    return train_files, val_files

def update_data_yaml(old_yaml, new_yaml, data_folder):
    '''Updates the data.yaml file for the YOLO annotations.'''
    
    # Load the old YAML file
    with open(old_yaml, 'r') as file:
        data = yaml.safe_load(file)
    
    # Extract class names from the old YAML file.
    names = data.get('names', {})
    
    # Create the new YAML structure
    new_data = {
        'names': names,
        'path': os.path.abspath(data_folder),
        'train': 'images/train',
        'val': 'images/val'
    }
    
    # Save the new YAML file
    with open(new_yaml, 'w') as file:
        yaml.dump(new_data, file, default_flow_style=False)

def main(args):
    data_folder = args.data_location

    # Extract dataset name from the data folder path.
    dataset_name = data_folder.split('/')[-1]

    # Define test folder location.
    test_folder = f'{args.test_location}/{dataset_name}'
    
    images_folder = args.images_location

    # Read all file names in the dataset into a list
    with open(f'{data_folder}/train.txt', "r") as file:
        files = [line.strip().split("/")[-1].replace('.png', '.txt') for line in file]

    # Full size of the original dataset.
    full_sample_size = len(files)
    
    # Split off test set.
    if args.split_test:
        train_files, test_files = split_test(files, data_folder, test_folder, args.test_size, args.seed)

    else:
        # If no test set is split off, save the whole sample as the training set.
        train_files = files

    # Split off validation set from (remaining) training set.
    if args.split_val:
        train_sample_size = len(train_files)
        
        # Adjust validation size if test set has been split off.
        val_size = full_sample_size * args.val_size / train_sample_size
        
        train_files, val_files = split_val(train_files, data_folder, val_size, args.seed)

    else:
        val_files = []

    # Remove the train.txt file generated by CVAT.
    if args.remove_traintxt:
        train_txt_path = f'{data_folder}/train.txt'

        if os.path.exists(train_txt_path):
            os.remove(train_txt_path)

    # Copy images to correct directories.
    splits = {'train' : train_files, 'val' : val_files, 'test' : test_files}

    for split, files in splits.items():
        if split != 'test':
            if len(files) > 0:
                os.makedirs(f'{data_folder}/images/{split}', exist_ok=True)
                        
            for file in files:
                image_file = file.replace('.txt', '.png')

                shutil.copy(f'{images_folder}/{image_file}',
                            f'{data_folder}/images/{split}/{image_file}')
                
        else:
            if len(files) > 0:
                os.makedirs(f'{test_folder}/images', exist_ok=True)

            for file in files:
                image_file = file.replace('.txt', '.png')

                shutil.copy(f'{images_folder}/{image_file}',
                        f'{test_folder}/images/{image_file}')

    # Update data.yaml file
    update_data_yaml(f'{data_folder}/data.yaml', f'{data_folder}/data.yaml', data_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--data_location", type=str, help="Location of the original dataset, from CVAT.")
    parser.add_argument("--test_location", type=str, default="test_sets", help="Location to save test set.")
    parser.add_argument("--images_location", type=str, help="Location of the images in the dataset.")
    parser.add_argument("--split_test", type=bool, default=True, help="Split off test set. If False, only one dataset is created, which includes train and validation sets. If True, an additional dataset with only validation set is created.")
    parser.add_argument("--remove_traintxt", type=bool, default=True, help="Remove the train.txt file generated by CVAT.")
    parser.add_argument("--split_val", type=bool, default=True, help="Split off validation set. Default (recommended): true.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Ratio of the test set (0 to 1).")
    parser.add_argument("--val_size", type=float, default=0.1, help="Ratio of the validation set (0 to 1).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")

    args = parser.parse_args()
    
    main(args)