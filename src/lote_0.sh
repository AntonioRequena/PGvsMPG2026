bases=("birds" "bibtex""Corel5k" "emotions" "genbase" "medical" "rcv1subset1" "rcv1subset2" "rcv1subset3" "rcv1subset4" "scene" "yeast")
clasificadores=("MLkNN" "BRkNNaClassifier" "LabelPowerset")
ruidos=("add" "sub" "add-sub" "PUMN" "DAAS")
porcentajes=("0" "10" "20" "30" "40" "50" "60")
umbrales=("0" "0.1" "0.2" "0.3" "0.4" "0.5" "0.6" )
k=("1" "3" "5" "7" "11" "15" "21" "30")  # Valores de k para el clasificador MLkNN



# Plain1
#python3 -u Experiments.py --bbdd bibtex --case Plain1 
#python3 -u Experiments.py --bbdd birds --case Plain1 
#python3 -u Experiments.py --bbdd Corel5k --case Plain1 
#python3 -u Experiments.py --bbdd emotions --case Plain1
#python3 -u Experiments.py --bbdd genbase --case Plain1
#python3 -u Experiments.py --bbdd medical --case Plain1
#python3 -u Experiments.py --bbdd rcv1subset1 --case Plain1
#python3 -u Experiments.py --bbdd rcv1subset2 --case Plain1
#python3 -u Experiments.py --bbdd rcv1subset3 --case Plain1
#python3 -u Experiments.py --bbdd rcv1subset4 --case Plain1 
#python3 -u Experiments.py --bbdd scene --case Plain1
#python3 -u Experiments.py --bbdd yeast --case Plain1

#Plain2
python3 -u Experiments.py --bbdd birds --case Plain2 
python3 -u Experiments.py --bbdd bibtex --case Plain2 
python3 -u Experiments.py --bbdd Corel5k --case Plain2 
python3 -u Experiments.py --bbdd emotions --case Plain2 
python3 -u Experiments.py --bbdd genbase --case Plain2 
python3 -u Experiments.py --bbdd medical --case Plain2 
python3 -u Experiments.py --bbdd rcv1subset1 --case Plain2 
python3 -u Experiments.py --bbdd rcv1subset2 --case Plain2 
python3 -u Experiments.py --bbdd rcv1subset3 --case Plain2 
python -u Experiments.py --bbdd rcv1subset4 --case Plain2 
python3 -u Experiments.py --bbdd scene --case Plain2 
python3 -u Experiments.py --bbdd yeast --case Plain2 

# 
python3 -u Experiments.py --bbdd bibtex --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd Corel5k --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd emotions --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd genbase --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd medical --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd rcv1subset1 --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd rcv1subset2 --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd rcv1subset3 --case Plain2 --cls LabelPowerset 
python -u Experiments.py --bbdd rcv1subset4 --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd scene --case Plain2 --cls LabelPowerset 
python3 -u Experiments.py --bbdd yeast --case Plain2 --cls LabelPowerset 


python3 -u Experiments.py --bbdd birds --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd bibtex --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd Corel5k --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd emotions --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd genbase --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd medical --case Plain2 --cls BRkNNaClassifier  
python3 -u Experiments.py --bbdd rcv1subset1 --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd rcv1subset2 --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd rcv1subset3 --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd rcv1subset4 --case Plain2 --cls BRkNNaClassifier  
python3 -u Experiments.py --bbdd scene --case Plain2 --cls BRkNNaClassifier 
python3 -u Experiments.py --bbdd yeast --case Plain2 --cls BRkNNaClassifier 


# MPG con algoritmo de clasificacion MLkNN
#python3 -u Experiments.py --bbdd birds --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls MLkNN --noise swap --percen 0
#python3 -u Experiments.py --bbdd genbase --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd medical --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd scene --case MPG --cls MLkNN --noise swap --percen 0 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls MLkNN --noise swap --percen 0 

# MPG con algoritmo de clasificacion MLkNN
#python3 -u Experiments.py --bbdd birds --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd medical --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd scene --case MPG --cls MLkNN --noise swap --percen 20 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls MLkNN --noise swap --percen 20 


# MPG con algoritmo de clasificacion MLkNN
#python3 -u Experiments.py --bbdd birds --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd medical --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd scene --case MPG --cls MLkNN --noise swap --percen 40 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls MLkNN --noise swap --percen 40 



# MPG con algoritmo de clasificacion LabelPowerset
#python3 -u Experiments.py --bbdd birds --case MPG --cls LabelPowerset --noise swap --percen 0 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls LabelPowerset --noise swap --percen 0 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd emotions --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd genbase --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd medical --case MPG --cls LabelPowerset --noise swap --percen  0 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls LabelPowerset --noise swap --percen  0  
#python3 -u Experiments.py --bbdd scene --case MPG --cls LabelPowerset --noise swap --percen  0 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls LabelPowerset --noise swap --percen  0  

# MPG con algoritmo de clasificacion LabelPowerset
#python3 -u Experiments.py --bbdd birds --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd emotions --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd genbase --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd medical --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd scene --case MPG --cls LabelPowerset --noise swap --percen  20  
#python3 -u Experiments.py --bbdd yeast --case MPG --cls LabelPowerset --noise swap --percen  20  

# MPG con algoritmo de clasificacion LabelPowerset
#python3 -u Experiments.py --bbdd birds --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd medical --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd scene --case MPG --cls LabelPowerset --noise swap --percen  40 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls LabelPowerset --noise swap --percen  40 


# MPG con algoritmo de clasificacion BRkNNaClassifier
#python3 -u Experiments.py --bbdd birds --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd medical --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd scene --case MPG --cls BRkNNaClassifier --noise swap --percen  0 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls BRkNNaClassifier --noise swap --percen  0 

# MPG con algoritmo de clasificacion BRkNNaClassifier
#python3 -u Experiments.py --bbdd birds --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd medical --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd scene --case MPG --cls BRkNNaClassifier --noise swap --percen  20 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls BRkNNaClassifier --noise swap --percen  20 

# MPG con algoritmo de clasificacion BRkNNaClassifier
#python3 -u Experiments.py --bbdd birds --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd bibtex --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd Corel5k --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd emotions --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd medical --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd genbase --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset1 --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset2 --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset3 --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd rcv1subset4 --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd scene --case MPG --cls BRkNNaClassifier --noise swap --percen  40 
#python3 -u Experiments.py --bbdd yeast --case MPG --cls BRkNNaClassifier --noise swap --percen  40 








#python3 -u Experiments.py --bbdd birds --case RaKEL --cls LabelPowerset --rakel_labelset 3 --rakel_models 20 --rakel_thresh 0.5 --rakel_seed 0 

#python3 -u Experiments.py --bbdd birds --case RaKEL --cls MLkNN --rakel_labelset 3 --rakel_models 20 --rakel_thresh 0.5 --rakel_seed 0 

#python3 -u Experiments.py --bbdd birds --case RaKEL --cls BRkNNaClassifier --rakel_labelset 3 --rakel_models 20 --rakel_thresh 0.5 --rakel_seed 0 
