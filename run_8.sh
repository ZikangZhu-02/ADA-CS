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


#for ADA_AL in 'AADA' 'random' 'LAS' ; do
#  python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_2 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0
#
#  python main.py --cfg configs/digits_none.yaml --gpu 0 --log log/digits/test_2 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0
#done


#for ADA_AL in 'AADA' 'random' 'LAS' ; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#
#  python main.py --cfg configs/digits_none.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0
#done

#for ADA_AL in 'AADA' 'MHP' ; do
#  python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL $ADA_AL ADA.DA mme
#
#  python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL $ADA_AL ADA.DA mme
#done

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL AADA ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL MHP ADA.DA mme
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL MHP ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL LAS ADA.DA mme
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL LAS ADA.DA mme
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL BADGE ADA.DA mme
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL BADGE ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL random ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL random ADA.DA ft
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL BADGE ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL BADGE ADA.DA ft
#
#python main.py --cfg configs/domainnet.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL CLUE ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL CLUE ADA.DA ft

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_2 ADA.AL BADGE ADA.DA ft

#for ADA_AL in 'AADA' 'leastConfidence'; do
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

# python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_3 ADA.AL BADGE ADA.DA ft

#for ADA_AL in 'AADA' 'MHP'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS [8,16,24,32,39]
#
#  python main.py --cfg configs/office31_none.yaml --gpu 0 --log log/office31/test_round_3  ADA.AL $ADA_AL  ADA.DA mme ADA.ROUNDS [8,16,24,32,39]
#done

#python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_ratio_3  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.7 ADA.BUDGET 0.1
#
#python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/test_ratio_4  ADA.AL AADA ADA.DA mme ADA_CS.RATIO 0.9 ADA.BUDGET 0.1

#for ADA_AL in 'AADA' 'leastConfidence'; do
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 5 ADA_CS.S_K 20 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 10 ADA_CS.S_K 20 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 15 ADA_CS.S_K 20 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 5 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 10 ADA.BUDGET 0.1
#
#  python main.py --cfg configs/officehome_RSUT_sfda.yaml --gpu 0 --log log/oh_RSUT/test_MK2  ADA.AL $ADA_AL  ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 15 ADA.BUDGET 0.1
#done


for ADA_AL in 'coreset' 'LAS' 'leastConfidence' 'entropy' 'MHP'; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5

  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.0
done


for ADA_AL in 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5

  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_4 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.0
done