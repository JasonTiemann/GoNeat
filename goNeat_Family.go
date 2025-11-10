package GoNeat

import(
	// "fmt"
	"math"
)

type family struct{
	nets []Net
	representitive Net
	lastFitnessIncrease int
	champion Net
	familyNum int
	avgFitness float64
	netDistances []float64
}

func (f *family) add(addNet Net){
	f.nets = append(f.nets,addNet)
}

func (f *family) netDistance(newNet Net, differenceWeights []float64) bool{
	maxNetGene := 0
	for _, conn := range newNet.connections{
		if(conn.geneticMarker>maxNetGene){
			maxNetGene=conn.geneticMarker
		}
	}
	var biasDifferences float64
	var biasCount int
	disjointConns := 0.0
	excessConns := 0.0
	for _,famConn := range f.representitive.connections{
		isMatch := false
		var matchWeight float64
		for _,newNetConn := range newNet.connections{
			if (newNetConn.geneticMarker==famConn.geneticMarker){
				isMatch=true
				matchWeight = newNetConn.weight
				break
			}
		}
		if (isMatch){
			biasDifferences += math.Abs(matchWeight - famConn.weight)
			biasCount++
		}else{
			if (famConn.geneticMarker>maxNetGene){
				excessConns++
			}else{
				disjointConns++
			}
		}
	}
	largerGeneome := math.Max(float64(len(newNet.connections)),float64(len(f.representitive.connections)))
	difference := ((disjointConns*differenceWeights[0])/largerGeneome)+((excessConns*differenceWeights[1])/largerGeneome)+((biasDifferencesdifferenceWeights[2])/float64(biasCount))
	return difference
}

// func (f *family) printNets(){
// 	fmt.Println("Family: ",f.genotype)
// 	for _,net:=range f.nets{
// 		net.Print(false)
// 	}
// }