#for ADA_AL in 'margin' 'CLUE' ; do
#  python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL $ADA_AL ADA.DA mme
#
#  python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL $ADA_AL ADA.DA mme
#done


#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL CLUE ADA.DA mme

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL CLUE ADA.DA mme
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL leastConfidence ADA.DA mme

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_1 ADA.AL leastConfidence ADA.DA mme
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL leastConfidence ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL leastConfidence ADA.DA ft

#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL margin ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL margin ADA.DA ft
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL entropy ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL entropy ADA.DA ft
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL coreset ADA.DA ft
#
#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL coreset ADA.DA ft

#python main.py --cfg configs/domainnet_none.yaml --gpu 0 --log log/domainnet/test_2 ADA.AL BADGE ADA.DA ft

#for ADA_AL in 'AADA' 'random' 'LAS' 'coreset' 'entropy'; do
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
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA ft ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA dann ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#done
#
#for ADA_AL in 'entropy' 'coreset'; do
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA ft ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#
#  python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_css  ADA.AL $ADA_AL  ADA.DA dann ADA.BUDGET 0.05 SEED [0] ADA.ROUNDS 5
#done
#python main.py --cfg configs/domainnet_last.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL margin ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL leastConfidence ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL CLUE ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_6 ADA.AL coreset ADA.DA mme ADA_CS.M 20 ADA_CS.S_K 20 TRAINER.MAX_UDA_EPOCHS 20

#python main.py --cfg configs/domainnet_none.yaml --gpu 1 --log log/domainnet/test_1 ADA.AL leastConfidence ADA.DA mme

#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL leastConfidence ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#python main.py --cfg configs/domainnet.yaml --gpu 0 --log log/domainnet/test_7 ADA.AL AADA ADA.DA ft ADA_CS.M 20 ADA_CS.S_K 20
#
#
#for ADA_AL in 'MHP' 'margin' 'entropy' 'coreset'; do
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA shot ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]
#
#  python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/test_sfda_new  ADA.AL $ADA_AL ADA.DA ft_tgt ADA.BUDGET 0.05 ADA.ROUNDS [8,16,24,32,39]
#done


#for ADA_AL in 'coreset' 'LAS' 'leastConfidence'; do
##  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
#  python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_mme_5 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5 ADA_CS.M 10 ADA_CS.S_K 10
#
##  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_6 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.1 ADA_CS.M 10 ADA_CS.S_K 10
#done


for ADA_AL in 'entropy' 'MHP' 'random' 'BADGE' 'CLUE' 'margin' 'AADA'; do
#  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_4 ADA.AL $ADA_AL ADA.DA ft ADA.BUDGET 300.0 ADA_CS.RATIO 0.16
  python main.py --cfg configs/digits.yaml --gpu 1 --log log/digits/test_mme_5 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.5 ADA_CS.M 10 ADA_CS.S_K 10
#  python main.py --cfg configs/digits_2.yaml --gpu 0 --log log/digits/test_mme_6 ADA.AL $ADA_AL ADA.DA mme ADA.BUDGET 300.0 ADA_CS.RATIO 0.1 ADA_CS.M 10 ADA_CS.S_K 10
done