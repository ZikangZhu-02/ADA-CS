# Table 1
# office-home 5%-budget
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA ft
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA mme
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA RAA
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA LAA

# office-home 10%-budget
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA RAA LADA.S_M 5 ADA.BUDGET 0.1
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA LAA LADA.S_M 5 ADA.BUDGET 0.1

# office-home rsut 10%-budget
python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/LADA ADA.AL LAS ADA.DA RAA LADA.S_M 5 ADA.BUDGET 0.1
python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/LADA ADA.AL LAS ADA.DA LAA LADA.S_M 5 ADA.BUDGET 0.1

# office-31 5%-budget
python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/LADA ADA.AL LAS ADA.DA LAA
python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/LADA ADA.AL LAS ADA.DA ft ADA.BUDGET 0.1

# visda 5%-budget
python main.py --cfg configs/visda.yaml --gpu 0 --log log/visda/LADA ADA.AL LAS ADA.DA LAA

# digits 5%-budget
python main.py --cfg configs/digits.yaml --gpu 0 --log log/digits/test_1 ADA.AL random ADA.DA mme


python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_1  ADA.AL random  ADA.DA dann ADA_CS.RATIO 0.0 ADA.ROUNDS [0,9]

python main.py --cfg configs/accident.yaml --gpu 1 --log log/accident/test_1  ADA.AL random  ADA.DA dann ADA_CS.RATIO 0.5 ADA.ROUNDS [0,9]


python main.py --cfg configs/office31.yaml --gpu 1 --log log/office31/test_sfda_2 ADA.AL MHP  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02

python main.py --cfg configs/office31_none.yaml --gpu 1 --log log/office31/test_sfda_2 ADA.AL MHP  ADA.DA shot ADA.ROUNDS 5 OPTIM.ADAPT_LR 0.02