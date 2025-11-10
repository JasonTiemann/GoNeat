package GoNeat

import(
	"math"
	"math/rand"
	"time"
)

type node struct{
	// weight float64
	// bias float64
	value float64
	activationFunc string
	geneticMarker int
}

func newNode(geneticMarker int) node{
	rand.Seed(time.Now().UTC().UnixNano())
	returnNode := node{
		// bias:(rand.Float64()*4)-2,
		// weight:(rand.Float64()*4)-2,
		activationFunc:"Sigmoid",
		geneticMarker:geneticMarker,
	}
	return returnNode
}

func (n *node) add(amt float64){
	n.value+=amt
}



func (n *node) clear(){
	n.value = 0
}

// func (n *node) randomizeActivationFunction(){
// 	activations := []string{"Sigmoid","Tanh","BigTanh","BigSig","Linear","ReLU"}
// 	n.activationFunc = activations[rand.Intn(len(activations))]
// }


func (n *node) activate() float64{
	var output float64
	switch n.activationFunc{
		case "Sigmoid":
			output = 1 / (1 + math.Exp(-1 * n.value))
		case "Tanh":
			output = 2 * (1 / (1 + math.Exp(-2 * n.value))) - 1
		case "BigTanh":
			output = 2 * (n.value / (1 + math.Abs(2*n.value))) - 1
		case "BigSig":
			output = n.value / (1 + math.Abs(n.value))
		case "Linear":
			output = n.value
		default: //ReLU
			output = math.Abs(n.value)
	}
	output = 1 / (1 + math.Exp(-1 * n.value))
	n.value = 0;
	return output //(output*n.weight)+n.bias
}
