datasets=("btmri" "chmnist" "covid" "ctkidney" "dermamnist" "kneexray" "kvasir" "lungcolon" "octmnist" "retina")


for dataset in "${datasets[@]}"
do
   bash scripts/medcop/base2new.sh data $dataset
done
