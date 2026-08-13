#for ADA_AL in 'random' 'entropy' 'margin' 'coreset' 'leastConfidence'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_2  ADA.AL $ADA_AL  ADA.DA ft
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'coreset'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_6  ADA.AL $ADA_AL  ADA.DA dann
#done

#for ADA_AL in 'margin' 'CLUE'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_4  ADA.AL $ADA_AL  ADA.DA mme
#done

#python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/test_1 ADA.AL CLUE ADA.DA dann ADA.BUDGET 0.1

#python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_6  ADA.AL coreset  ADA.DA dann


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_7  ADA.AL coreset  ADA.DA dann ADA_CS.S_K 5
#
#python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_7  ADA.AL coreset  ADA.DA dann ADA_CS.S_K 5

#python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_1 ADA.AL random ADA.DA dann ADA.BUDGET 0.1

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA' 'random' 'LAS' 'TQS' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1 SEED [4,5]
#
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1 SEED [4,5]
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA' 'random' 'LAS' 'TQS' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.M 10 ADA.BUDGET 0.1
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_6  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05
#done
#
#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_6  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03
#done


#for ADA_AL in 'margin' 'MHP'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_sfda_2  ADA.AL $ADA_AL  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda_2  ADA.AL $ADA_AL  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02
#done

#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_5  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_6  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03

#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_5  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_6  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL random ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20


#for ADA_AL in 'random' 'LAS' 'BADGE' 'entropy' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_mme  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#done
#
#for ADA_AL in 'random' 'LAS' 'BADGE' 'entropy' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_mme_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05
#done
#
#for ADA_AL in 'random' 'LAS' 'BADGE' 'entropy' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_mme_15  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#done

#for ADA_AL in 'random' 'LAS' 'BADGE' 'entropy' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_mme_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03
#done
#
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_mme_15  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_8 ADA.AL $ADA_AL ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_8 ADA.AL $ADA_AL ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#done


for ADA_AL in 'coreset' 'LAS' 'leastConfidence' 'entropy' 'MHP' 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
  python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_mme_13 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.0
done