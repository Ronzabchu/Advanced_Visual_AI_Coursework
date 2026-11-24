#USE THIS TO RUN TRAINING
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train_dip.py --config config_dip.yaml --exp_folder exp_dip --exp_name test1