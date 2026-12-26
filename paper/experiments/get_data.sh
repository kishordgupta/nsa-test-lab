#!/bin/sh
# Downloads the data sets of benchmark_collections.py into DIR/pyod and
# DIR/adbench: 17 files from the PyOD repository and 47 from ADBench.
# Usage: sh get_data.sh DIR
set -e
dir=${1:?usage: sh get_data.sh DIR}
mkdir -p "$dir/pyod" "$dir/adbench"

for name in arrhythmia cardio glass ionosphere letter lympho mnist musk optdigits \
    pendigits pima satellite satimage-2 shuttle vertebral vowels wbc; do
  curl -sL --fail -o "$dir/pyod/$name.mat" \
    "https://raw.githubusercontent.com/yzhao062/pyod/master/notebooks/data/$name.mat"
done

for name in 1_ALOI 2_annthyroid 3_backdoor 4_breastw 5_campaign 6_cardio \
    7_Cardiotocography 8_celeba 9_census 10_cover 11_donors 12_fault 13_fraud \
    14_glass 15_Hepatitis 16_http 17_InternetAds 18_Ionosphere 19_landsat 20_letter \
    21_Lymphography 22_magic.gamma 23_mammography 24_mnist 25_musk 26_optdigits \
    27_PageBlocks 28_pendigits 29_Pima 30_satellite 31_satimage-2 32_shuttle 33_skin \
    34_smtp 35_SpamBase 36_speech 37_Stamps 38_thyroid 39_vertebral 40_vowels \
    41_Waveform 42_WBC 43_WDBC 44_Wilt 45_wine 46_WPBC 47_yeast; do
  curl -sL --fail -o "$dir/adbench/$name.npz" \
    "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/$name.npz"
done
echo "$(ls "$dir/pyod" | wc -l) PyOD files, $(ls "$dir/adbench" | wc -l) ADBench files"
