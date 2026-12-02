export PYTHONPATH="SynthesisNet/other/Single-Player-MCTS/"
export BUILDING_BLOCKS_FILE=data/assets/building-blocks/enamine_us_matched.csv ; 
export RXN_TEMPLATE_FILE=data/assets/reaction-templates/hb.txt ; 
export RXN_COLLECTION_FILE=data/assets/reaction-templates/reactions_hb.json.gz ; 
export EMBEDDINGS_KNN_FILE=data/assets/building-blocks/enamine_us_emb_fp_256.npy ; 
python script/train/train-rl.py \
    --surrogate result/logs/gnn/surrogates/600000_all/ckpts.epoch=69-val_nn_accuracy_loss=0.52.ckpt \
    --hash-dir result/hash_table-bb=1000-prods=2_new/ \
    --building_blocks_file $BUILDING_BLOCKS_FILE \
    --rxn_templates_file $RXN_TEMPLATE_FILE \
    --rxns_collection_file $RXN_COLLECTION_FILE \
    --embeddings_knn_file $EMBEDDINGS_KNN_FILE \
    --skeleton_class 1 \
    --split valid \
    --test-iters 1 \
    --ncpu 1 \
    --method forward \
    --num-simulations 1000 \
    --lr 0.01
# Alternative parameters for script/train/train-rl.py:
#     --skeleton-set-file result/viz/top_1000/skeletons-top-1000-train.pkl \
#     --hash-dir result/hash_table-bb=1000-prods=2_new/ \
#     --out-dir SynthesisNet/result/viz/top_1000 \
#     --top-k 1 \
#     --forcing-eval \
#     --test-correct-method reconstruct \
#     --filter-only rxn bb \
#     --top-bbs-file result/viz/programs/program_cache-bb=1000-prods=2/bblocks-top-1000.txt \
#     --ncpu 1 \
