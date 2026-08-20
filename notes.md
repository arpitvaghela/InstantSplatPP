```sh


module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest 

mamba create -p /data/yyang305/avaghel3/driving_recon/envs/instantsplat python=3.10.13 cmake=3.14.0 -y

source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat

pip install uv

uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

uv pip install -r requirements.txt

python -m pip uninstall -y numpy opencv-python
python -m pip install --no-cache-dir "numpy<2" "opencv-python<4.12"

pip install "setuptools<81"

# pip install -v --no-build-isolation ./submodules/simple-knn
# pip install -v --no-build-isolation ./submodules/diff-gaussian-rasterization
# pip install -v --no-build-isolation ./submodules/fused-ssim


# constraints: keep NumPy < 2 and OpenCV compatible
cat > constraints.txt << 'EOF'
opencv-python<4.12
EOF

# install from local repo (already under third_party/)
pip install -e third_party/mapanything -c constraints.txt

# enforce NumPy<2 (in case it was upgraded), then rebuild CUDA submodules
python -m pip install --no-cache-dir "numpy<2"

rm -rf submodules/simple-knn/build \
       submodules/diff-gaussian-rasterization/build \
       submodules/fused-ssim/build

pip install -v --no-build-isolation ./submodules/simple-knn
pip install -v --no-build-isolation ./submodules/diff-gaussian-rasterization
pip install -v --no-build-isolation ./submodules/fused-ssim

cd croco/models/curope/
python setup.py build_ext --inplace
cd ../../../
```


Waymo processing
```sh 
module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat

python init_geo_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/validation/ --batch_size 4 --num_workers 4 --writer_workers 20 --plain

python init_geo_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/validation/ --batch_size 4 --num_workers 4 --writer_workers 20 --variant li --step 8
# for data curation
python init_geo_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/training/ --batch_size 4 --num_workers 4 --writer_workers 20 --variant ma li
```

Waymo train and render
```bash
CUDA_VISIBLE_DEVICES=0,1 python train_and_render_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/validation/ --gpus 0 1 --overwrite 

CUDA_VISIBLE_DEVICES=0,1 python train_and_render_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/validation/ --gpus 0 1 --workers_per_gpu 6 --variant ma --checkpoints 100 250 500 --step 16

CUDA_VISIBLE_DEVICES=0,1 python train_and_render_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/training/ --gpus 0 1 --workers_per_gpu 6 --variant ma --checkpoints 100 250 500 --step 16

CUDA_VISIBLE_DEVICES=0,1 python train_and_render_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/training/ --gpus 0 1 --workers_per_gpu 6 --checkpoints 100 250 500
```

```bash
module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat
python shift_render_waymo.py \
        --data_root /scratch/avaghel3/datasets/waymo/processed/validation \
        --iterations 500 --gpus 0 1 --workers_per_gpu 8 # --variant 
```