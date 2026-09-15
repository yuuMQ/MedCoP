datasets=("btmri" "chmnist" "covid" "ctkidney" "dermamnist" "kneexray" "kvasir" "lungcolon" "octmnist" "retina")

for dataset in "${datasets[@]}"
do
  python parse_test_res.py --directory output/base2new/train_base/$dataset/shots_16/MedCoP/nctx4_cscFalse_ctpend --test-log
done

