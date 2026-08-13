#for ADA_AL in 'random' 'entropy' 'margin' 'coreset' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_2  ADA.AL $ADA_AL  ADA.DA ft
#done


#python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31  ADA.AL random  ADA.DA ft
#
#python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31  ADA.AL random  ADA.DA ft


#for ADA_AL in 'random' 'entropy'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_6  ADA.AL $ADA_AL  ADA.DA dann
#done
#
#
#for ADA_AL in 'random' 'entropy'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_6  ADA.AL $ADA_AL  ADA.DA dann
#done

#python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_7  ADA.AL entropy  ADA.DA dann ADA_CS.S_K 5
#
#python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_6  ADA.AL entropy  ADA.DA dann

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_7  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.S_K 5
#done


#for ADA_AL in 'BADGE' 'random' 'TQS' 'LAS'; do
#  python main.py --cfg configs/officehome_none.yaml --gpu 0 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'TQS' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA.BUDGET 0.1
#done
#
#
#python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_1 ADA.AL coreset ADA.DA mme
#
#python main.py --cfg configs/digits_none.yaml --gpu 0 --log log/digits/test_1 ADA.AL coreset ADA.DA mme


#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_1_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 1
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_1_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 1
#done
#
#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_2_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 3
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_2_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 3
#done
#
#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_3_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_3_ft  ADA.AL $ADA_AL  ADA.DA ft ADA.ROUNDS 5
#done

#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#done

#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_4 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_4 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#done

#python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL random  ADA.DA dann ADA.ROUNDS 5
#
#python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL random  ADA.DA dann ADA.ROUNDS 5

#for ADA_AL in 'CLUE' 'LAS' 'MHP' 'margin' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_5 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_5 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#done
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_5  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_6  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL LAS ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL MHP ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL margin ADA.DA mme
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL random ADA.DA mme
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL AADA ADA.DA mme

python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL CLUE ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20 ADA_CS.RATIO 0.0

python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20

python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL random ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20 ADA_CS.M 20 ADA_CS.S_K 20