#for ADA_AL in 'BADGE' 'AADA' 'CLUE' 'MHP' 'TQS' 'LAS'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_2  ADA.AL $ADA_AL  ADA.DA ft
#done

#for ADA_AL in 'AADA' 'coreset' 'TQS' 'LAS'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_6  ADA.AL $ADA_AL  ADA.DA dann
#done
#
#for ADA_AL in 'AADA' 'TQS' 'LAS'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_6  ADA.AL $ADA_AL  ADA.DA dann
#done

#python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_7  ADA.AL BADGE  ADA.DA dann ADA_CS.S_K 5
#
#python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_7  ADA.AL BADGE  ADA.DA dann
#
#python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_7  ADA.AL BADGE  ADA.DA dann ADA_CS.S_K 10
#
#for ADA_AL in 'BADGE' 'random' 'TQS'; do
#  python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL BADGE  ADA.DA dann ADA_CS.M 5 ADA.BUDGET 0.1
#
#python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL LAS  ADA.DA dann ADA_CS.M 5 ADA.BUDGET 0.1
#python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL LAS  ADA.DA dann ADA_CS.M 10 ADA.BUDGET 0.1
#
#for ADA_AL in 'entropy' 'coreset'; do
#  python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.M 5 ADA.BUDGET 0.1
#  python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.M 10 ADA.BUDGET 0.1
#  python main.py --cfg configs/officehome_none.yaml --gpu 1 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 1
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 1
#done
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_2  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 3
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_2  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 3
#done
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 5
#done


#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence' 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS [8,16,24,32,39]
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_weight_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1 ADA_CS.USE_ALIGN False
#done
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_weight_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1 ADA_CS.USE_LABEL False  ADA_CS.USE_ALIGN False
#done

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_5 ADA.AL LAS ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_5 ADA.AL MHP ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL BADGE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20 ADA_CS.M 20 ADA_CS.S_K 20
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL MHP ADA.DA mme
#
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL margin ADA.DA mme
#
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL LAS ADA.DA mme


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_ratio_3  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.7 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_ratio_4  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.9 ADA.BUDGET 0.1
#done


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_8 ADA.AL $ADA_AL ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_8 ADA.AL $ADA_AL ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#done


#for ADA_AL in 'coreset' 'LAS' 'leastConfidence' 'entropy' 'MHP' 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
##  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
##  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_13 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.1
##  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_12 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 300.0 ADA_CS.M 20 ADA_CS.S_K 20
#done

python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_13 ADA.AL MHP ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.0