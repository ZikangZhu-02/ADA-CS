for ADA_AL in 'BADGE' 'AADA' 'CLUE' 'MHP' 'TQS' 'LAS'; do
  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_2  ADA.AL $ADA_AL  ADA.DA ft
done
