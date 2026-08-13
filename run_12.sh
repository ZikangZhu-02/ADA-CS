#for ADA_AL in 'MHP' 'leastConfidence' 'entropy'; do
#  python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_uda ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 TRAINER.MAX_UDA_EPOCHS 20
#done

#python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_4 ADA.AL BADGE ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#
#python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL BADGE ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16

#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_css  ADA.AL CLUE  ADA.DA ft ADA_CS.M 10 ADA.BUDGET 0.1 SEED [0]
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_css  ADA.AL CLUE  ADA.DA ft ADA_CS.M 10 ADA.BUDGET 0.1 SEED [0]
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_css  ADA.AL LAS  ADA.DA ft ADA_CS.M 10 ADA.BUDGET 0.1 SEED [0]
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_css  ADA.AL LAS  ADA.DA ft ADA_CS.M 10 ADA.BUDGET 0.1 SEED [0]

#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA ft ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.01
#
#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA ft ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.01
#
#
##['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA', 'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY',
## 'LA', 'ME', 'MD', 'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV',
## 'NH', 'NJ', 'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY', 'PR']
#
#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA mme ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_1  ADA.AL LAS  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#
#python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_1  ADA.AL LAS  ADA.DA ft ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.01

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA ft ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.01
#
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA ft ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.01
#
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#
#  python main.py --cfg configs/taxi.yaml --gpu 1 --log log/taxi/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] OPTIM.ADAPT_LR 0.05
#done

#for ADA_AL in 'LAS' 'CLUE'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA ft ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA dann ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#done
#
#
#for ADA_AL in 'entropy' 'coreset'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA ft ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA dann ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#done


#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL leastConfidence ADA.DA mme

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL CLUE ADA.DA mme

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL coreset ADA.DA mme

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL leastConfidence ADA.DA mme

#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL MHP ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL CLUE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0

#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20 ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL random ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20 ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL leastConfidence ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL leastConfidence ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL leastConfidence ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL AADA ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_fig  ADA.AL CLUE  ADA.DA dann ADA_CS.M 10 ADA.BUDGET 0.1

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_mme  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#done
#
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_mme_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05
#done
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_mme_15  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_mme_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03
done


python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_mme_3  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03