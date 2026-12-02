# python script/preprocess/analyze-skeletons.py \
#     --skeleton-file result/viz/top_1000/skeletons-top-1000.pkl \
#     --input-file data/pre-process/syntrees/synthetic-trees-top-1000-filtered.json.gz \
#     --visualize-dir result/viz/top_1000/

# python script/preprocess/analyze-skeletons.py \
#     --skeleton-file result/viz/skeletons.pkl \
#     --input-file data/pre-process/syntrees/synthetic-trees-filtered.json.gz \
#     --visualize-dir result/viz/

for split in {'train','valid','test'}; 
do
    python script/preprocess/analyze-skeletons.py \
        --skeleton-file result/viz/skeletons-${split}.pkl \
        --skeleton-canonical-file result/viz/skeletons.pkl \
        --input-file data/pre-process/syntrees/synthetic-trees-filtered-${split}.json.gz \
        --visualize-dir result/viz/
done
