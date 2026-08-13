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

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA' 'random' 'LAS' 'TQS' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 0 --log log/oh_RSUT/test_3  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' ; do
#  python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_2 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0
#
#  python main.py --cfg configs/digits_none.yaml --gpu 0 --log log/digits/test_2 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0
#done


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' ; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#
#  python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0
#done

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'LAS'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 1
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 1
#done
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'LAS'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_2  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 3
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_2  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 3
#done
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'LAS'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS 5
#done


#for ADA_AL in 'MHP' 'margin' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_sfda  ADA.AL $ADA_AL ADA.DA shot ADA.BUDGET 0.1 ADA.ROUNDS [8,16,24,32,39] ADA_CS.RATIO 0.0
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_sfda  ADA.AL $ADA_AL ADA.DA ft_tgt ADA.BUDGET 0.1 ADA.ROUNDS [8,16,24,32,39] ADA_CS.RATIO 0.0
#done

#for ADA_AL in 'MHP' 'margin' 'entropy'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda  ADA.AL $ADA_AL ADA.DA shot ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda  ADA.AL $ADA_AL ADA.DA ft_tgt ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]
#done

#python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda  ADA.AL coreset ADA.DA shot ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]

#python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda  ADA.AL coreset ADA.DA ft_tgt ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_1  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.1 ADA.ROUNDS [8,16,24,32,39]
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_2  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.3 ADA.ROUNDS [8,16,24,32,39]
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_ratio_3  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.7 ADA.ROUNDS [8,16,24,32,39]
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_ratio_4  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.9 ADA.ROUNDS [8,16,24,32,39]
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_1  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.1 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_2  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.3 ADA.BUDGET 0.1
#done

#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_3  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.7 ADA.ROUNDS [8,16,24,32,39]
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_4  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.9 ADA.ROUNDS [8,16,24,32,39]

#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_3  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.7 ADA.BUDGET 0.1
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_ratio_4  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.9 ADA.BUDGET 0.1


#python main.py --cfg configs/domainnet_last.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL LAS ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL AADA ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL random ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL CLUE ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_6 ADA.AL entropy ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL margin ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL margin ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL MHP ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_7 ADA.AL MHP ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_dann  ADA.AL MHP ADA.DA dann ADA.BUDGET 0.05 ADA.ROUNDS 5 SEED [2]
#
#for ADA_AL in 'margin' 'entropy' 'coreset' 'random'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_mme  ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_dann  ADA.AL $ADA_AL ADA.DA dann ADA.BUDGET 0.05 ADA.ROUNDS 5
#done

#for ADA_AL in 'MHP' 'margin' 'entropy' 'coreset'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA shot ADA.BUDGET 0.05 ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02
#
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA ft_tgt ADA.BUDGET 0.05 ADA.ROUNDS 5
#done


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_ratio_1  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.1 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_ratio_2  ADA.AL $ADA_AL ADA.DA mme ADA_CS.RATIO 0.3 ADA.BUDGET 0.1
#done