#for ADA_AL in 'LAS' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 1 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 15 ADA.BUDGET 0.1
#done


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_4  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9]
#
#  python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_4  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9]
#done

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
##  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
##  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_8  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#done


#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy' 'margin' 'leastConfidence' 'CLUE' 'MHP' 'BADGE'; do
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_5  ADA.AL $ADA_AL  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#
#  python main.py --cfg configs/accident.yaml --gpu 0 --log log/accident/test_5  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9] ADA.BUDGET 0.1
#done


#for ADA_AL in 'LAS' 'coreset'; do
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 15 ADA.BUDGET 0.1
#done
#
#
#for ADA_AL in 'leastConfidence' 'AADA'; do
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 15 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2_new  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 15 ADA.BUDGET 0.1
#done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_weight_1_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_ALIGN False ADA.BUDGET 0.1
done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_weight_2_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_LABEL False ADA.BUDGET 0.1
done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_weight_3_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.USE_LABEL False ADA_CS.USE_ALIGN False ADA.BUDGET 0.1
done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_MK_1_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 1 ADA_CS.S_K 10 ADA.BUDGET 0.1
done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_MK_2_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 10 ADA_CS.S_K 0 ADA.BUDGET 0.1
done

for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
  python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT_new/test_MK_3_1  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.RATIO 0.5 ADA_CS.M 1 ADA_CS.S_K 0 ADA.BUDGET 0.1
done