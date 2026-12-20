[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/activating-more-pixels-in-image-super/image-super-resolution-on-set5-4x-upscaling)](https://paperswithcode.com/sota/image-super-resolution-on-set5-4x-upscaling?p=activating-more-pixels-in-image-super)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/activating-more-pixels-in-image-super/image-super-resolution-on-urban100-4x)](https://paperswithcode.com/sota/image-super-resolution-on-urban100-4x?p=activating-more-pixels-in-image-super)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/activating-more-pixels-in-image-super/image-super-resolution-on-set14-4x-upscaling)](https://paperswithcode.com/sota/image-super-resolution-on-set14-4x-upscaling?p=activating-more-pixels-in-image-super)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/activating-more-pixels-in-image-super/image-super-resolution-on-manga109-4x)](https://paperswithcode.com/sota/image-super-resolution-on-manga109-4x?p=activating-more-pixels-in-image-super)

# メモ（使い方）

## 注意: Real-ESRGAN とは別の Python 環境を使う
- HAT は `basicsr==1.3.4.9` 固定、Real-ESRGAN は `basicsr>=1.4.2` が必要。
  同じ環境に入れるとどちらかが壊れるので、HAT 専用の環境を作る。
- 古い basicsr は新しい Python では入らないことが多いので、Python 3.10 くらいを使う。
- 実行するコマンドはすべて HAT フォルダ（この README がある場所）で行う。

## 1. 環境を作る（初回だけ）
```
# まだ無ければ: git clone https://github.com/haru452/HAT.git ; cd HAT
py -3.10 -m venv .venv-hat
.venv-hat\Scripts\activate
# PyTorch を先に入れる。cu121 の部分は自分の GPU / CUDA に合わせる
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python setup.py develop
```
- 2回目からは `.venv-hat\Scripts\activate` だけでよい。
- `No module named 'torchvision.transforms.functional_tensor'` と出たら、
  basicsr の `data/degradations.py` の該当 import を
  `from torchvision.transforms.functional import rgb_to_grayscale` に書き換える。

## 2. データを用意する
| 置き場所 | 中身 |
|---|---|
| `datasets/GT` | 学習用の高解像度画像 |
| `datasets/LR` | 学習用の低解像度画像（下のスクリプトで作る） |
| `datasets/LR_bilinear` | bilinear 版の学習用の低解像度画像（`--method bilinear` で作る） |
| `datasets/val/GT`, `datasets/val/LR` | 検証用（学習に使わない画像を 50〜100 枚ほど） |
| `experiments/pretrained_models/HAT-L_SRx2_ImageNet-pretrain.pth` | 学習済みの重み（下の Google Drive から） |

LR 画像の作り方（GT を 1/2 に縮小。GT と同じファイル名で出力）:
```
python options/make_lr.py
python options/make_lr.py --gt datasets/val/GT --lr datasets/val/LR
```
- 縮小は既定で bicubic。`--method bilinear` で bilinear になる。
- 縦横が 2 の倍数でない画像は飛ばされる。`--crop-gt` を付けると GT の端を切ってそろえる（GT を上書きする）。
- GT 画像の短辺が 128 未満だと学習でエラーになる。

## 3. 学習する（ファインチューニング x2）
```
python hat/train.py -opt options/train/train_HAT-L_SRx2_finetune.yml
```
- 設定は `options/train/train_HAT-L_SRx2_finetune.yml`。データや重みのパスを変えるときはここを直す。
- 結果（ログ・重み）は `experiments/train_HAT-L_SRx2_finetune/` に保存される。
- GPU のメモリが足りないときは yml の `batch_size_per_gpu` を下げる。

### Real-ESRGAN と同じ劣化の LR で学習する場合
```
python hat/train.py -opt options/train/train_HAT-L_SRx2_finetune_realesrgan.yml
```
- `datasets/LR` は使わない。学習中に `datasets/GT` から、Real-ESRGAN と同じ仕組み（basicsr の 2 段階の劣化）で毎回 LR を作る。ただし設定でランダムなリサイズ・2 回目のぼかし・sinc・JPEG は切ってあり、実際にかかるのは次の行の弱い劣化だけ。
- 劣化の値は EDSR の学習と同じ `Real-ESRGAN/EDSR/degradation_lunar_mild.yml`（月面向けの弱い劣化：ぼかし → 1/2 に縮小 → 白黒ノイズ。sinc と JPEG はなし）。
- 正解は強調しない（`gt_usm: false`、EDSR の既定と同じ）。
- **LR を前もって作る必要はない**（`options/make_lr.py` は不要）。
- 検証は bicubic 版と同じ `datasets/val`（全 1909 枚、1 回約 9.5 時間）。検証は 30k・60k・90k iter と最後の計 4 回で、全体で約 3 日 1 時間。結果は `experiments/train_HAT-L_SRx2_finetune_realesrgan/` に保存される。

### ぼかしを弱めた劣化で学習する場合（blur055 / blur045-065）
```
python hat/train.py -opt options/train/train_HAT-L_SRx2_finetune_realesrgan_blur045-065.yml
```
- 上の `train_HAT-L_SRx2_finetune_realesrgan.yml`（mild）から、ぼかし `blur_sigma` だけを変えた設定。ノイズ・初期重み・学習回数などは同じ。
  - `..._blur055.yml`: `[0.55, 0.5501]`（カメラの PSF σ 0.55 にほぼ固定。basicsr は下限 < 上限が必要なので幅 0.0001 を付けた）
  - `..._blur045-065.yml`: `[0.45, 0.65]`（0.55 を中心に幅を持たせた版）
- **`blur045-065` の val は 400 枚だけ**（`meta_info_file: datasets/val/val400_meta.txt`。`val_freq` と重みの保存 `save_checkpoint_freq` は変えていない）。EDSR の `--val_max_images 400` と同じ 400 枚のファイル名リストで、Real-ESRGAN 側で作ったものをコピーして使う。手順と確認は `Real-ESRGAN/README.md` の「val を 400 枚に絞る」。`blur055` は val を全枚使う（mild と同じ）。
- 結果は `experiments/<yml の name>/` に保存される（mild の結果とは重ならない）。
- 理由と、Real-ESRGAN・EDSR 側の同じ設定は `Real-ESRGAN/README.md` の「ぼかしを弱めた劣化で学習し直す」を見る。

### bilinear で縮小した LR で学習する場合
bicubic 版との違いは、学習用 LR を bilinear で縮小することだけ。iteration・学習率・バッチサイズ・検証の回数はすべて同じ。

**手順**
1. サーバーで最新のコードにする（bilinear 用の yml と `--method` はこの更新で入った）
   ```
   git pull
   ```
2. bilinear で LR を作る（初回だけ。`datasets/GT` → `datasets/LR_bilinear`）
   ```
   python options/make_lr.py --method bilinear --lr datasets/LR_bilinear
   ```
   - 最後に「完了(スキップ/エラー 0 件)」と出ればよい。スキップがあるときは `--crop-gt` を付けて作り直す。
   - 枚数が GT と同じか確かめる: `ls datasets/GT | wc -l` と `ls datasets/LR_bilinear | wc -l`
3. 学習を始める（SSH が切れても止まらないように `nohup` で動かす）
   ```
   nohup python hat/train.py -opt options/train/train_HAT-L_SRx2_finetune_bilinear.yml > train_out_bilinear.log 2>&1 &
   ```
4. 進み具合を見る
   ```
   tail -5 train_out_bilinear.log
   ```
5. 終わったら推論する（約 3 日 1 時間後。重みは `experiments/train_HAT-L_SRx2_finetune_bilinear/models/`）
   ```
   python hat/infer.py --weight experiments/train_HAT-L_SRx2_finetune_bilinear/models/net_g_100000.pth
   ```

**メモ**
- 検証は bicubic 版・Real-ESRGAN 方式と同じ `datasets/val`（bicubic で縮小した LR、全 1909 枚）。3 つを同じ検証データで比べるため。検証は 30k・60k・90k・最後の 4 回。
- 結果（ログ・重み）は `experiments/train_HAT-L_SRx2_finetune_bilinear/` に保存される。
- 別の学習が動いている間は始めない（GPU のメモリが足りなくなる）。

### 学習の止め方・注意
- BasicSR は学習の最後（`End of training.` のあと）にもう一度検証をする。最後の iter が `val_freq` の倍数だと、同じ検証を 2 回することになる。1 回目の結果がログに出ていて、重み（`models/net_g_<iter>.pth`）が保存されていれば、`kill <PID>` で止めてよい。
- 学習中は GPU のメモリをほぼ使い切るので、同時に推論や別の学習を動かさない。

## 4. 推論する（学習した重みで超解像する）
正解画像はいらない。フォルダに入れた低解像度の画像を 2 倍にして保存する。
```
mkdir -p datasets/infer_input        # ここに超解像したい画像を入れる
python hat/infer.py --weight experiments/train_HAT-L_SRx2_finetune/models/net_g_100000.pth
```
Real-ESRGAN 方式で学習した重みを使う例（入力フォルダとタイルの大きさも変える）:
```
python hat/infer.py --weight experiments/train_HAT-L_SRx2_finetune_realesrgan/models/net_g_100000.pth \
    --input datasets/infer_input --tile_size 128
```

| 引数 | 省略したとき | 説明 |
|---|---|---|
| `--weight` | （必須） | 使う重み（.pth）。`experiments/<実験名>/models/` にある |
| `--input` | `datasets/infer_input` | 超解像したい画像のフォルダ |
| `--name` | 重みのパスから自動（`<実験名>_<重みの名前>`） | 結果フォルダの名前 |
| `--tile_size` | 256 | 画像をこの大きさに分けて処理する。メモリ不足で落ちたら 128 に下げる（16 の倍数） |

- 結果は `results/<name>/visualization/<入力フォルダ名>/<元の名前>_<name>.png` に保存される。
  例: `results/train_HAT-L_SRx2_finetune_net_g_100000/visualization/infer_input/`
- 重みごとに結果フォルダが分かれるので、bicubic 版と Real-ESRGAN 方式の結果を並べて比べられる。
- 同じ名前の結果フォルダがすでにあると、古いほうは名前の後ろに日時が付いて残る。
- 白黒の画像を入れても、出力は 3 チャンネル（RGB）の png になる。
- そのほかの設定（モデルの形・タイルの重なりなど）は `options/test/HAT-L_SRx2_finetune_infer.yml` から読む。
  yml だけで動かす場合は `python hat/test.py -opt options/test/HAT-L_SRx2_finetune_infer.yml`（重みは yml の `pretrain_network_g`）。


# HAT [![Replicate](https://replicate.com/cjwbw/hat/badge)](https://replicate.com/cjwbw/hat)

### Activating More Pixels in Image Super-Resolution Transformer [[Paper Link]](https://arxiv.org/abs/2205.04437)
[Xiangyu Chen](https://chxy95.github.io/), [Xintao Wang](https://xinntao.github.io/), [Jiantao Zhou](https://www.fst.um.edu.mo/personal/jtzhou/), [Yu Qiao](https://scholar.google.com.hk/citations?user=gFtI-8QAAAAJ) and [Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ&hl=zh-CN)

### HAT: Hybrid Attention Transformer for Image Restoration [[Paper Link]](https://arxiv.org/abs/2309.05239)
[Xiangyu Chen](https://chxy95.github.io/), [Xintao Wang](https://xinntao.github.io/), [Wenlong Zhang](https://wenlongzhang0517.github.io/), [Xiangtao Kong](https://xiangtaokong.github.io/), [Jiantao Zhou](https://www.fst.um.edu.mo/personal/jtzhou/), [Yu Qiao](https://scholar.google.com.hk/citations?user=gFtI-8QAAAAJ) and [Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ&hl=zh-CN)

## Updates
- ✅ 2022-05-09: Release the first version of the paper at Arxiv.
- ✅ 2022-05-20: Release the codes, models and results of HAT.
- ✅ 2022-08-29: Add a Replicate demo for SRx4.
- ✅ 2022-09-25: Add the tile mode for inference with limited GPU memory.
- ✅ 2022-11-24: Upload a GAN-based HAT model for **Real-World SR** (Real_HAT_GAN_SRx4.pth). 
- ✅ 2023-03-19: Update paper to CVPR version. Small HAT models are added.
- ✅ 2023-04-05: Upload the HAT-S codes, models and results. 
- ✅ 2023-08-01: Upload another GAN model for sharper results (Real_HAT_GAN_SRx4_sharper.pth). 
- ✅ 2023-08-01: Upload the training configs for the **Real-World GAN-based model**.
- ✅ 2023-09-11: Release the extended version of the paper at [Arxiv](https://arxiv.org/abs/2309.05239).
- **(To do)** Add the tile mode for Replicate demo. 
- **(To do)** Update the Replicate demo for Real-World SR. 
- **(To do)** Add HAT models for Multiple Image Restoration tasks. 

## Overview
<img src="https://raw.githubusercontent.com/chxy95/HAT/master/figures/Performance_comparison.png" width="600"/>

**Benchmark results on SRx4 without ImageNet pretraining. Mulit-Adds are calculated for a 64x64 input.**
| Model | Params(M) | Multi-Adds(G) | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
|-------|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|:---------:|
| [SwinIR](https://github.com/JingyunLiang/SwinIR) |   11.9    | 53.6 | 32.92 | 29.09 | 27.92 | 27.45 | 32.03 |
| HAT-S |   9.6    | 54.9 | 32.92 | 29.15 | 27.97 | 27.87 | 32.35 |
| HAT |   20.8    | 102.4 | 33.04 | 29.23 | 28.00 | 27.97 | 32.48 |

## Real-World SR Results
**Note that:**
- The default settings in the training configs (almost the same as Real-ESRGAN) are for training **Real_HAT_GAN_SRx4_sharper**.
- **Real_HAT_GAN_SRx4** is trained using similar settings without USM the ground truth.
- **Real_HAT_GAN_SRx4** would have better fidelity.
- **Real_HAT_GAN_SRx4_sharper** would have better perceptual quality.

**Results produced by** Real_HAT_GAN_SRx4_sharper.pth.

<img src="https://raw.githubusercontent.com/chxy95/HAT/master/figures/Visual_Results.png" width="800"/>

**Comparison with the state-of-the-art Real-SR methods.**

<img src="https://raw.githubusercontent.com/chxy95/HAT/master/figures/Comparison.png" width="800"/>

## Citations
#### BibTeX

    @InProceedings{chen2023activating,
        author    = {Chen, Xiangyu and Wang, Xintao and Zhou, Jiantao and Qiao, Yu and Dong, Chao},
        title     = {Activating More Pixels in Image Super-Resolution Transformer},
        booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
        month     = {June},
        year      = {2023},
        pages     = {22367-22377}
    }

    @article{chen2023hat,
      title={HAT: Hybrid Attention Transformer for Image Restoration},
      author={Chen, Xiangyu and Wang, Xintao and Zhang, Wenlong and Kong, Xiangtao and Qiao, Yu and Zhou, Jiantao and Dong, Chao},
      journal={arXiv preprint arXiv:2309.05239},
      year={2023}
    }

## Environment
- [PyTorch >= 1.7](https://pytorch.org/) **(Recommend **NOT** using torch 1.8!!! It would cause abnormal performance.)**
- [BasicSR == 1.3.4.9](https://github.com/XPixelGroup/BasicSR/blob/master/INSTALL.md) 
### Installation
Install Pytorch first.
Then,
```
pip install -r requirements.txt
python setup.py develop
```

## How To Test

Without implementing the codes, [chaiNNer](https://github.com/chaiNNer-org/chaiNNer) is a nice tool to run our models.

Otherwise, 
- Refer to `./options/test` for the configuration file of the model to be tested, and prepare the testing data and pretrained model.  
- The pretrained models are available at
[Google Drive](https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/1u2r4Lc2_EEeQqra2-w85Xg) (access code: qyrl).  
- Then run the following codes (taking `HAT_SRx4_ImageNet-pretrain.pth` as an example):
```
python hat/test.py -opt options/test/HAT_SRx4_ImageNet-pretrain.yml
```
The testing results will be saved in the `./results` folder.  

- Refer to `./options/test/HAT_SRx4_ImageNet-LR.yml` for **inference** without the ground truth image.

**Note that the tile mode is also provided for limited GPU memory when testing. You can modify the specific settings of the tile mode in your custom testing option by referring to `./options/test/HAT_tile_example.yml`.**

## How To Train
- Refer to `./options/train` for the configuration file of the model to train.
- Preparation of training data can refer to [this page](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md). ImageNet dataset can be downloaded at the [official website](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php).
- The training command is like
```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 --master_port=4321 hat/train.py -opt options/train/train_HAT_SRx2_from_scratch.yml --launcher pytorch
```
- Note that the default batch size per gpu is 4, which will cost about 20G memory for each GPU.  

The training logs and weights will be saved in the `./experiments` folder.

## Results
The inference results on benchmark datasets are available at
[Google Drive](https://drive.google.com/drive/folders/1t2RdesqRVN7L6vCptneNRcpwZAo-Ub3L?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/1CQtLpty-KyZuqcSznHT_Zw) (access code: 63p5).


## Contact
If you have any question, please email chxy95@gmail.com or join in the [Wechat group of BasicSR](https://github.com/XPixelGroup/BasicSR#-contact) to discuss with the authors.
