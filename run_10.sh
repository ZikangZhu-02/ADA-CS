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


#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA' 'random' 'LAS' 'TQS' 'entropy'; do
#  python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_3 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#done

#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'AADA' 'random' 'LAS' 'BADGE' 'entropy'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_K  ADA.AL $ADA_AL ADA.DA mme ADA_CS.S_K 0 ADA.BUDGET 0.1 SEED \[0\]
#done
#
#for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP'; do
#  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT/test_MK  ADA.AL $ADA_AL ADA.DA mme ADA_CS.M 1 ADA_CS.S_K 0 ADA.BUDGET 0.1 SEED \[0\]
#done

#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_1  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#done

#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_4 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_4 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#done
#
##python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_3  ADA.AL LAS  ADA.DA dann ADA.ROUNDS 5
##
##python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_3  ADA.AL LAS  ADA.DA dann ADA.ROUNDS 5
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_round_5 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_round_5 ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#done


#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_5  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.1
#
#python main.py --cfg configs/officehome_RSUT_none.yaml --gpu 1 --log log/oh_RSUT/test_6  ADA.AL BADGE  ADA.DA mme ADA_CS.M 10 ADA.BUDGET 0.05

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_2  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9]
#
#  python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9]
#done


#for ADA_AL in 'CLUE' 'BADGE'; do
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#done

#python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_dann  ADA.AL CLUE ADA.DA dann ADA.BUDGET 0.05 ADA.ROUNDS 5 SEED [2]
#
#for ADA_AL in 'LAS' 'AADA' 'BADGE' 'leastConfidence' ; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_mme  ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 0.05 ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_dann  ADA.AL $ADA_AL ADA.DA dann ADA.BUDGET 0.05 ADA.ROUNDS 5
#done
#
#for ADA_AL in 'MHP' 'margin' 'entropy' 'coreset'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA shot ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]  OPTIM.ADAPT_LR 0.02
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA ft_tgt ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]
#done


#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_1_new  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#done
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_2_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#done
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [10,20,30]
#done
#
#for ADA_AL in 'entropy' 'coreset' 'BADGE' 'random' 'AADA'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_4_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#done
#
#
#
#for ADA_AL in 'LAS' 'MHP' 'margin' 'CLUE' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_1_new  ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20]
#done
#
#for ADA_AL in 'LAS' 'MHP' 'margin' 'CLUE' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_2_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [20,39]
#done
#
#for ADA_AL in 'LAS' 'MHP' 'margin' 'CLUE' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [10,20,30]
#done
#
#for ADA_AL in 'LAS' 'MHP' 'margin' 'CLUE' 'leastConfidence'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_4_new ADA.AL $ADA_AL  ADA.DA dann ADA.ROUNDS [8,16,24,32]
#done


for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_weight_1_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_ALIGN False ADA.BUDGET 0.1
done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_weight_2_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_LABEL False ADA.BUDGET 0.1
done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_weight_3_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_LABEL False ADA_CS.USE_ALIGN False ADA.BUDGET 0.1
done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_MK_1_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 1 ADA_CS.S_K 10 ADA.BUDGET 0.1
done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_MK_2_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 10 ADA_CS.S_K 0 ADA.BUDGET 0.1
done

for ADA_AL in 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 1 --log log/oh_RSUT_new/test_MK_3_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 1 ADA_CS.S_K 0 ADA.BUDGET 0.1
done