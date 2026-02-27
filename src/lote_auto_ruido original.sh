
#Lanzamiento de algoritmos de introducción de ruido



#!/bin/bash



bases=("birds" "bibtex""Corel5k" "emotions" "genbase" "medical" "rcv1subset1" "rcv1subset2" "rcv1subset3" "rcv1subset4" "scene" "yeast")
clasificadores=("MLkNN" "BRkNNaClassifier" "LabelPowerset")
ruidos=("add" "sub" "add-sub" "PUMN" "DAAS")
porcentajes=("0" "10" "20" "30" "40" "50" "60")
umbrales=("0" "0.1" "0.2" "0.3" "0.4" "0.5" "0.6" )
k=("1" "3" "5" "7" "11" "15" "21" "30")  # Valores de k para el clasificador MLkNN




COMMAND="python3 -u Experiments.py "  # Comando a ejecutar (puede ser un ejecutable o script)



# Este es el script para todos los tipos de ruido excepto para el ruido swap
# Bucle para iterar sobre cada fichero


#for base in "${bases[@]}"
#do
#    for clasificador in "${clasificadores[@]}"
#    do
#        for porcentaje in "${porcentajes[@]}"
#        do
#            echo $COMMAND --bbdd "$base" --case MPG --cls "$clasificador" --noise swap --percen "$porcentaje"  
#            $COMMAND --bbdd "$base" --case MPG --cls "$clasificador" --noise swap --percen "$porcentaje"   
#        done
#    done
#done
#echo  "Finalizado el procesamiento de los archivos con ruido swap.


# Bucle para iterar sobre todos los demás tipos de ruido
for base in "${bases[@]}"
do
    for clasificador in "${clasificadores[@]}"
    do
        for ruido in "${ruidos[@]}"
        do
            for porcentaje in "${porcentajes[@]}"
            do
                for umbral in "${umbrales[@]}"
                do
                    echo $COMMAND --bbdd "$base" --case MPG --cls "$clasificador" --noise "$ruido" --percen "$porcentaje" --prob "$umbral"  
                    $COMMAND --bbdd "$base" --case MPG --cls "$clasificador" --noise "$ruido" --percen "$porcentaje" --prob "$umbral"  
                done
            done
        done
    done
done

echo "Finalizado el procesamiento de todos los archivos."

