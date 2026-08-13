#for ADA_AL in 'BADGE' 'AADA' 'CLUE' 'MHP' 'TQS' 'LAS'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_2  ADA.AL $ADA_AL  ADA.DA ft
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_4  ADA.AL $ADA_AL  ADA.DA dann
#done
#
#for ADA_AL in 'margin' 'CLUE'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_4  ADA.AL $ADA_AL  ADA.DA mme
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA'; do
#  python main.py --cfg configs/officehome_none.yaml --gpu 1 --log log/oh/test_2  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE'; do
#  python main.py --cfg configs/officehome2.yaml --gpu 1 --log log/oh/test_3  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done
#
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE'; do
#  python main.py --cfg configs/officehome2_none.yaml --gpu 1 --log log/oh/test_3  ADA.AL $ADA_AL  ADA.DA dann  ADA.BUDGET 0.1
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'TQS' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT_uda.yaml --gpu 1 --log log/oh_RSUT/test_4  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_uda.yaml --gpu 1 --log log/oh_RSUT/test_4  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.RATIO 0.0 ADA.BUDGET 0.1
#done


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_6  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05
#done
#
#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_6  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03
#done

#for ADA_AL in 'coreset' 'entropy'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_sfda_2  ADA.AL $ADA_AL  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_sfda_2  ADA.AL $ADA_AL  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02
#done

#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_5  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.15
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_6  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.03

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL random ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL AADA ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_5 ADA.AL entropy ADA.DA mme TRAINER.MAX_UDA_EPOCHS 20

#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL CLUE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL coreset ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL random ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL CLUE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0


#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL margin ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL coreset ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL BADGE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL LAS ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL MHP ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL leastConfidence ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#
#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0

#python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL CLUE ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL $ADA_AL ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#  python main.py --cfg configs/domainnet_LAS.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL $ADA_AL ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#done
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL CLUE ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL leastConfidence ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL CLUE ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0 SEED [0]
#
#
#for ADA_AL in 'coreset' 'LAS' 'leastConfidence' 'entropy' 'MHP'; do
##  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
##  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.0
#
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.5
#
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.5 ADA_CS.M 20 ADA_CS.S_K 20
#done
#
#
#for ADA_AL in 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
##  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
##  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.0
#
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.5
#
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.5 ADA_CS.M 20 ADA_CS.S_K 20
#done


for ADA_AL in 'coreset' 'LAS' 'leastConfidence' 'entropy' 'MHP'; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_10 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.1

  python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_mme_11 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.1

#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.1 ADA_CS.M 20 ADA_CS.S_K 20
done


for ADA_AL in 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_10 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.1

  python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_mme_11 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.1

#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_9 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA_CS.RATIO 0.1 ADA_CS.M 20 ADA_CS.S_K 20
done


for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_9 ADA.AL $ADA_AL ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20

  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_9 ADA.AL $ADA_AL ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20 ADA_CS.RATIO 0.0
done