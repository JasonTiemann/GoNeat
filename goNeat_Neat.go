package GoNeat

import(
	"math"
	"math/rand"
	"time"
	"fmt"
	"strconv"
)


type neat struct{
	// Family-Specific
	lastFamilyNum int
	families []family
	killFamilyAfterNStagnations int
	familyDifference float64
	differenceWeights []float64
	netDistancesList []float64
	// Used In Testing
	fitnessTest FitnessTest
	maxGenerations int
	netsPerGeneration int
	keepTopNNets int
	fitnessMethod string
	percentageOfPopViaMutation float64
	// For Mutation/Breeding
	connectionMutateChance float64
	connectionResetChance float64
	connectionDeactivateChance float64
	interspeciesMatingChance float64
	newNodeProb float64
	newLinkProb float64
	// For Genetic Numbers
	nodeLastGeneticNumber int
	connectionLastGeneticNumber int
	pastConnectionGenotypes map[int]map[int]int
	// Net Options
	allowRecursive bool
	inputWidth int
	outputWidth int
}


func (n *neat) createNewNetFamily(newNet Net){
	n.lastFamilyNum++
	n.families = append(n.families,family{
		nets:[]Net{newNet},
		representitive:newNet,
		champion:newNet,
		familyNum:n.lastFamilyNum,
	})
}

func (n *neat) addNet(newNet Net){
	if (len(n.families) == 0){
		n.createNewNetFamily(newNet)
	}else{
		foundMatch := false
		for i:=0;i<len(n.families);i++{
			netDistance := n.families[i].netDistance(newNet,n.differenceWeights)
			if (netDistance < n.familyDifference){
				n.families[i].add(newNet)
				n.netDistancesList.Add(netDistance)
				foundMatch = true
				break
			}
		}
		if (!foundMatch){
			n.createNewNetFamily(newNet)
		}
	}
}

func (n *neat) getConnectionGenotype(conn connection) int{
	_,geneRowExists := n.pastConnectionGenotypes[conn.fromNode.geneticMarker]
	if (!geneRowExists){n.pastConnectionGenotypes[conn.fromNode.geneticMarker] = make(map[int]int)}
	genotype,geneExists := n.pastConnectionGenotypes[conn.fromNode.geneticMarker][conn.toNode.geneticMarker]
	if (geneExists){
		return genotype
	}else{
		n.connectionLastGeneticNumber++
		n.pastConnectionGenotypes[conn.fromNode.geneticMarker][conn.toNode.geneticMarker] = n.connectionLastGeneticNumber
		return n.connectionLastGeneticNumber
	}
}

type FitnessTest func(Net) float64


type NeatOptions struct{
	FitnessTest FitnessTest
	MaxGenerations int
	NetsPerGeneration int
	FitnessMethod string
	AllowRecursive bool
	KeepTopNNets int
	// Advanced
	KillFamilyAfterNStagnations int
	FamilyDifference float64
	DifferenceWeights []float64 //Disjoint-Excess-Bias
	ConnectionMutateChance float64
	ConnectionResetChance float64
	ConnectionDeactivateChance float64
	InterspeciesMatingChance float64
	PercentageOfPopViaMutation float64
	NewNodeProb float64
	NewLinkProb float64
}

func MakeNeat(inputLayerLen int, outputLayerLen int, options NeatOptions) neat{
	rand.Seed(time.Now().UTC().UnixNano())

	if (options.FitnessMethod==""){options.FitnessMethod="fitness"}
	if (options.MaxGenerations==0){options.MaxGenerations=500}
	if (options.NetsPerGeneration==0){options.NetsPerGeneration=100}
	if (options.KeepTopNNets==0){options.KeepTopNNets=options.NetsPerGeneration/2}
	if (options.FamilyDifference==0){options.FamilyDifference=3.0}
	if (options.KillFamilyAfterNStagnations==0){options.KillFamilyAfterNStagnations=15}
	if (len(options.DifferenceWeights)==0){options.DifferenceWeights=[]float64{1,1,1}}
	if (options.ConnectionMutateChance==0){options.ConnectionMutateChance=0.8}
	if (options.ConnectionResetChance==0){options.ConnectionResetChance=0.1}
	if (options.ConnectionDeactivateChance==0){options.ConnectionDeactivateChance=0.05}
	if (options.PercentageOfPopViaMutation==0){options.PercentageOfPopViaMutation=0.25}
	if (options.NewNodeProb==0){options.NewNodeProb=0.03}
	if (options.NewLinkProb==0){options.NewLinkProb=0.05}
	
	
	newNeat := neat{
		// Family-Specific
		killFamilyAfterNStagnations:options.KillFamilyAfterNStagnations,
		familyDifference:options.FamilyDifference,
		// Used In Testing
		fitnessTest:options.FitnessTest,
		maxGenerations:options.MaxGenerations,
		netsPerGeneration:options.NetsPerGeneration,
		keepTopNNets:options.KeepTopNNets,
		fitnessMethod:options.FitnessMethod,
		differenceWeights:options.DifferenceWeights,
		percentageOfPopViaMutation:options.PercentageOfPopViaMutation,
		// For Genetic Number
		nodeLastGeneticNumber:inputLayerLen+outputLayerLen,
		pastConnectionGenotypes:make(map[int]map[int]int),
		// For Mutation/Breeding
		connectionMutateChance:options.ConnectionMutateChance,
		connectionResetChance:options.ConnectionResetChance,
		connectionDeactivateChance:options.ConnectionDeactivateChance,
		interspeciesMatingChance:options.InterspeciesMatingChance,
		newNodeProb:options.NewNodeProb,
		newLinkProb:options.NewLinkProb,
		// Net Options
		allowRecursive:options.AllowRecursive,
		inputWidth:inputLayerLen,
		outputWidth:outputLayerLen,
	}
	baseNet := newNeat.makeFullConnectNet(inputLayerLen, outputLayerLen)
	for i:=0;i<newNeat.netsPerGeneration;i++{
		fmt.Printf("Making Net %d\n",i)
		// Create initial nets by randomized connections
		currNet := baseNet.Copy()
		for conn:=0;conn<len(currNet.connections);conn++{
			currNet.connections[conn].weight=(rand.Float64()*4)-2
		}
		currNet.fitness = newNeat.fitnessTest(currNet)
		newNeat.addNet(currNet)
	}
	return newNeat
}


func (n *neat) makeFullConnectNet(inputLayerLen, outputLayerLen int) Net{
	var currentNet Net
	// Input Layer
	var firstLayer []node
	for i:=0;i<inputLayerLen;i++{
		firstLayer = append(firstLayer,node{
			activationFunc:"Linear",
			geneticMarker:i+1,
		})
	}
	currentNet.layers = append(currentNet.layers, firstLayer)

	// Output Layer
	var outputLayer []node
	for i:=0;i<outputLayerLen;i++{
		outputLayer = append(outputLayer,node{
			activationFunc:"Linear",
			geneticMarker:inputLayerLen+i+1,
		})
	}
	currentNet.layers = append(currentNet.layers, outputLayer)

	// Create connections
	for inNode:=0;inNode<len(currentNet.layers[0]);inNode++{
		for outNode:=0;outNode<len(currentNet.layers[1]);outNode++{
			currentNet.addConnection(n.makeConnection(
				currentNet,
				pos{
					x:inNode,
					y:0,
				},
				pos{
					x:outNode,
					y:1,
				},
			))
		}
	}
	return currentNet
}

func (n *neat) makeConnection(currentNet Net, fromPos pos, toPos pos) connection{
	fromNodeGene := currentNet.layers[fromPos.y][fromPos.x].geneticMarker
	toNodeGene := currentNet.layers[toPos.y][toPos.x].geneticMarker
	isRecursive:=false
	if((fromPos.y>toPos.y) || (fromPos.y==toPos.y && fromPos.x>=toPos.x)){isRecursive=true}
	_, geneRowExists := n.pastConnectionGenotypes[fromNodeGene]
	if (!geneRowExists){n.pastConnectionGenotypes[fromNodeGene]=make(map[int]int)}
	genotype, geneExists := n.pastConnectionGenotypes[fromNodeGene][toNodeGene]
	if (!geneExists){
		n.connectionLastGeneticNumber++
		n.pastConnectionGenotypes[fromNodeGene][toNodeGene] = n.connectionLastGeneticNumber
		genotype = n.connectionLastGeneticNumber
	}
	newConn := connection{
		fromNode:pos{
			x:fromPos.x,
			y:fromPos.y,
			geneticMarker:fromNodeGene,
		},
		toNode:pos{
			x:toPos.x,
			y:toPos.y,
			geneticMarker:toNodeGene,
		},
		isRecursive:isRecursive,
		weight:(rand.Float64()*4)-2,
		isActive:true,
		geneticMarker:genotype,
	}
	newConn.geneticMarker = n.getConnectionGenotype(newConn)
	return newConn
}


func (n *neat) isBetterThan(currThing,newThing float64) bool{
	return (newThing>currThing && n.fitnessMethod=="fitness") || (newThing<currThing && n.fitnessMethod=="error")
}

func (n *neat) Test() Net{
	var bestNet Net
	if (n.fitnessMethod=="error"){bestNet.fitness = 99999999999999.9}
	for gen:=0;gen<n.maxGenerations;gen++{
		bestThisGen := 0.0
		totalFamFitness := 0.0
		for family:=0;family<len(n.families);family++{
			familyFitnessChanged := false
			familyFitness := 0.0
			for net:=0;net<len(n.families[family].nets);net++{
				fitness := n.families[family].nets[net].fitness
				// Get Family Fitness
				if (n.fitnessMethod=="error"){
					familyFitness += 1/(fitness*float64(len(n.families[family].nets)))
				}else{
					familyFitness += fitness/float64(len(n.families[family].nets))
				}
				// Get BestNet
				if (n.isBetterThan(bestNet.fitness,fitness)){
					bestNet = n.families[family].nets[net].Copy()

				}
				if (n.isBetterThan(n.families[family].champion.fitness,fitness)){
					n.families[family].champion = n.families[family].nets[net].Copy()
					n.families[family].lastFitnessIncrease = 0
					familyFitnessChanged = true
				}
				if ((fitness>bestThisGen && n.fitnessMethod=="fitness") || (fitness<bestThisGen && n.fitnessMethod=="error")){
					bestThisGen = fitness
				}
			}

			// Get family fitness
			n.families[family].avgFitness = familyFitness
			// If family has not increased max fitness in N gens, kill
			if (!familyFitnessChanged){
				n.families[family].lastFitnessIncrease++
			}
			if (len(n.families)>2 && n.families[family].lastFitnessIncrease>=n.killFamilyAfterNStagnations || len(n.families[family].nets)==0){
				n.families = append(n.families[:family],n.families[family+1:]...)
				family--
			}else{
				totalFamFitness += familyFitness
			}
		}
		avgNetDistance := getAverage(n.netDistancesList)
		n.netDistancesList = []float64{}
		fmt.Printf("BestNet of gen %d: %0.5f\t%s\t(%d Conns)\t Families: %d\t AvgFamilyDistance: %0.5f\n",gen,bestNet.fitness,bestNet.toString(),len(bestNet.connections),len(n.families),avgNetDistance)
		// Get rid of "chaff"
		if (totalFamFitness<=0){totalFamFitness=0.0000000001}
		totalKeptNets := 0
		for fam:=0;fam<len(n.families);fam++{
			// Determine how many nets family gets to keep
			keepNetsNum := int(math.Round((n.families[fam].avgFitness/totalFamFitness)*float64(n.keepTopNNets)))
			// fmt.Println(n.families[fam].avgFitness,totalFamFitness,n.keepTopNNets)
			if (keepNetsNum==0){
				n.families = append(n.families[:fam],n.families[fam+1:]...)
				fam--
			}else{
				if (keepNetsNum>len(n.families[fam].nets)){keepNetsNum=len(n.families[fam].nets)}
				totalKeptNets += keepNetsNum
				// If nets kept >= total nets, keep all
				if (keepNetsNum<len(n.families[fam].nets)) && keepNetsNum!=0{
					keepNets := make([]Net,keepNetsNum)
					if (n.fitnessMethod=="error"){
						for emptyNet:=0;emptyNet<len(keepNets);emptyNet++{
							keepNets[emptyNet].fitness = 99999999999999.9
						}
					}
					// Get top N nets
					for net:=0;net<len(n.families[fam].nets);net++{
						for keepNet:=0;keepNet<len(keepNets);keepNet++{
							if (n.isBetterThan(keepNets[keepNet].fitness,n.families[fam].nets[net].fitness)){
								temp := append([]Net{},keepNets[keepNet:len(keepNets)-1]...)
								keepNets = append(append(keepNets[:keepNet],n.families[fam].nets[net].Copy()),temp...)
							}
						}
					}
					// Drop all nets but best
					n.families[fam].nets = keepNets
				}
			}
		}


		// Produce next generation
		if (gen<n.maxGenerations-1){
			// If no families left, make new generation
			if (len(n.families)==0){
				baseNet := n.makeFullConnectNet(n.inputWidth,n.outputWidth)
				for i:=0;i<n.netsPerGeneration - totalKeptNets;i++{
					// Create new nets by randomized connections
					currNet := baseNet.Copy()
					for conn:=0;conn<len(currNet.connections);conn++{
						currNet.connections[conn].weight=(rand.Float64()*4)-2
					}
					currNet.fitness = n.fitnessTest(currNet)
					n.addNet(currNet)
				}
			}else{
				for newNetNum:=0;newNetNum<n.netsPerGeneration-totalKeptNets;newNetNum++{
					// Pick Family to generate new net from based on what percentage of 
					// the total family fitness they have
					randFamNum := rand.Float64()*0.99
					famValues := 0.0
					randFam := 0
					for (randFamNum > famValues){
						familyFitnessPercent := n.families[randFam].avgFitness/totalFamFitness
						famValues += familyFitnessPercent
						if (famValues>randFamNum || randFam >= len(n.families)-1){
							break
						}else{
							randFam++
						}
					}
					if (rand.Float64()<n.percentageOfPopViaMutation || len(n.families)==0){
						// Generate Net via mutation
						randNet := rand.Intn(len(n.families[randFam].nets))
						newNet := n.families[randFam].nets[randNet].Copy()
						newNetMutate := n.mutateNet(newNet)
						newNetMutate.fitness = n.fitnessTest(newNetMutate)
						n.addNet(newNetMutate)
					}else{
						// Generate Net via breeding
						randNet1 := rand.Intn(len(n.families[randFam].nets))
						randFam2 := randFam
						randNet2 := 0
						// Determine if interspecies mating will occur
						if (rand.Float64()<n.interspeciesMatingChance || len(n.families[randFam].nets) < 2){
							randFam2 = rand.Intn(len(n.families)-1)
							if (randFam2 >= randFam){randFam2++}
							randNet2 = rand.Intn(len(n.families[randFam2].nets))
						}else{
							randNet2 = rand.Intn(len(n.families[randFam].nets)-1)
							if (randNet2 >= randNet1){randNet2++}
						}
						newNet := n.breedNets(n.families[randFam].nets[randNet1].Copy(),n.families[randFam2].nets[randNet2].Copy())
						newNet.fitness = n.fitnessTest(newNet)
						n.addNet(newNet)
					}
				}
			}
		}
	}
	bestNet = bestNet.clean()
	bestNet.Reset()
	return bestNet
}

func (n *neat) mutateNet(currentNet Net) Net{
	// Mutate connections active & weight 
	currentNet.mutate(n.connectionMutateChance,n.connectionResetChance,n.connectionDeactivateChance)
	
	if (rand.Float64()<n.newLinkProb){
		// Make Connection
		var possibleConnections [][]pos
		maxFromRow := len(currentNet.layers)
		if (!n.allowRecursive){maxFromRow--}
		for fromRow:=0;fromRow<maxFromRow;fromRow++{
			for fromNode:=0;fromNode<len(currentNet.layers[fromRow]);fromNode++{
				startRow:=0
				if(!n.allowRecursive){startRow=fromRow+1}
				for toRow:=startRow;toRow<len(currentNet.layers);toRow++{
					for toNode:=0;toNode<len(currentNet.layers[toRow]);toNode++{
						fromPos := pos{x:fromNode,y:fromRow,geneticMarker:currentNet.layers[fromRow][fromNode].geneticMarker}
						toPos := pos{x:toNode,y:toRow,geneticMarker:currentNet.layers[toRow][toNode].geneticMarker}
						if (!currentNet.connectionExists(connection{fromNode:fromPos,toNode:toPos})){
							possibleConnections = append(possibleConnections,[]pos{fromPos,toPos})
						}
					}
				}
			}
		}
		if (len(possibleConnections)>0){
			chosenConn := rand.Intn(len(possibleConnections))
			currentNet.addConnection(
				n.makeConnection(
					currentNet,
					possibleConnections[chosenConn][0],
					possibleConnections[chosenConn][1],
				),
			)
		}
	}
	// Add node from forward-facing connections
	if (rand.Float64()<n.newNodeProb){
		// Get non-recursive connections
		var nonRecursiveConns []connection
		for _,conn := range currentNet.connections{
			if (conn.fromNode.y<conn.toNode.y && conn.isActive){
				nonRecursiveConns = append(nonRecursiveConns,conn)
			}
		}
		if (len(nonRecursiveConns)>0){
			connPos:=rand.Intn(len(nonRecursiveConns))
			selectedConn := nonRecursiveConns[connPos]
			var newNodePos pos
			n.nodeLastGeneticNumber++
			if (selectedConn.toNode.y-selectedConn.fromNode.y>1){
				currentNet.layers[selectedConn.fromNode.y+1] = append(currentNet.layers[selectedConn.fromNode.y+1],newNode(n.nodeLastGeneticNumber))
				// Mark New Node Position
				newNodePos.x = len(currentNet.layers[selectedConn.fromNode.y+1])-1
				newNodePos.y = selectedConn.fromNode.y+1
			}else{
				selectedConn.toNode.y+=1
				newRow := selectedConn.fromNode.y+1
				// Insert new node into new row
				tempEnd := append([][]node(nil),currentNet.layers[newRow:]...)
				currentNet.layers = append(append(currentNet.layers[:newRow],[]node{newNode(n.nodeLastGeneticNumber)}),tempEnd...)
				// Mark New Node Position
				newNodePos.x = len(currentNet.layers[newRow])-1
				newNodePos.y = newRow
				// Increment all connections
				for i:=0;i<len(currentNet.connections);i++{
					if (currentNet.connections[i].fromNode.y>=newRow){
						currentNet.connections[i].fromNode.y++
					}
					if (currentNet.connections[i].toNode.y>=newRow){
						currentNet.connections[i].toNode.y++
					}
				}
				for i:=0;i<len(nonRecursiveConns);i++{
					if (nonRecursiveConns[i].fromNode.y>=newRow){
						nonRecursiveConns[i].fromNode.y++
					}
					if (nonRecursiveConns[i].toNode.y>=newRow){
						nonRecursiveConns[i].toNode.y++
					}
				}
			}
			// Remove used connection
			nonRecursiveConns = append(nonRecursiveConns[:connPos],nonRecursiveConns[connPos+1:]...)
			for conn:=0;conn<len(currentNet.connections);conn++{
				if (currentNet.connections[conn].geneticMarker==selectedConn.geneticMarker){
					currentNet.connections[conn].isActive = false
					break
				}
			}

			// Add new connections
			firstConn := n.makeConnection(currentNet,selectedConn.fromNode,newNodePos)
			secondConn := n.makeConnection(currentNet,newNodePos,selectedConn.toNode)
			// Make new conns 1 to ease change
			firstConn.weight = 1
			secondConn.weight = selectedConn.weight

			currentNet.addConnection(firstConn)
			currentNet.addConnection(secondConn)
		}else{
			var fromNode pos
			var newNodePos pos
			var toNode pos
			n.nodeLastGeneticNumber++
			if (len(currentNet.layers)==2){
				currentNet.layers = [][]node{
					currentNet.layers[0],
					[]node{newNode(n.nodeLastGeneticNumber)},
					currentNet.layers[1],
				}
				fromNode.y=0
				fromNode.x=rand.Intn(len(currentNet.layers[0]))
				newNodePos.y=1
				newNodePos.x=0
				toNode.y=2
				toNode.x=rand.Intn(len(currentNet.layers[1]))
				// Increment connections
				for i:=0;i<len(currentNet.connections);i++{
					if (currentNet.connections[i].fromNode.y>=1){
						currentNet.connections[i].fromNode.y++
					}
					if (currentNet.connections[i].toNode.y>=1){
						currentNet.connections[i].toNode.y++
					}
				}
			}else{
				fromNode.y=rand.Intn(len(currentNet.layers)-1)
				fromNode.x=rand.Intn(len(currentNet.layers[fromNode.y]))
				// If fromNode is second to last, make new layer for newNode
				if (fromNode.y>=len(currentNet.layers)-2){
					endLayer := currentNet.layers[len(currentNet.layers)-1]
					currentNet.layers = append(append(currentNet.layers[:len(currentNet.layers)-1],[]node{newNode(n.nodeLastGeneticNumber)}),endLayer)
					newNodePos.y=fromNode.y+1
					newNodePos.x=0
					toNode.y=len(currentNet.layers)-1
					toNode.x=rand.Intn(len(currentNet.layers[toNode.y]))
					// Increment connections
					for i:=0;i<len(currentNet.connections);i++{
						if (currentNet.connections[i].fromNode.y>=newNodePos.y){
							currentNet.connections[i].fromNode.y++
						}
						if (currentNet.connections[i].toNode.y>=newNodePos.y){
							currentNet.connections[i].toNode.y++
						}
					}
				}else{
					newNodePos.y=fromNode.y+1
					newNodePos.x=len(currentNet.layers[newNodePos.y])
					toNode.y=rand.Intn(len(currentNet.layers)-(newNodePos.y+1))+newNodePos.y+1
					toNode.x=rand.Intn(len(currentNet.layers[toNode.y]))
					currentNet.layers[newNodePos.y] = append(currentNet.layers[newNodePos.y],newNode(n.nodeLastGeneticNumber))
				}
			}

			// Add new connections
			firstConn := n.makeConnection(currentNet,fromNode,newNodePos)
			secondConn := n.makeConnection(currentNet,newNodePos,toNode)

			currentNet.addConnection(firstConn)
			currentNet.addConnection(secondConn)
		}
	}
	return currentNet
}

func (n *neat) breedNets(net1 Net, net2 Net) Net{
	var newNet Net
	// Insert First Row
	newNet.layers = append(newNet.layers,[]node{})
	for i:=0;i<len(net1.layers[0]);i++{
		if (rand.Float64()<0.5){
			newNet.layers[0] = append(newNet.layers[0],net1.layers[0][i])
		}else{
			newNet.layers[0] = append(newNet.layers[0],net2.layers[0][i])
		}
	}

	// Hidden Layers
	betterNet := net1
	worstNet := net2
	if (net2.fitness > net1.fitness){
		betterNet = net2
		worstNet = net1
	}
	bestNetNodes := betterNet.getGeneticNumbers()

	hiddenLayerCount :=len(betterNet.layers)
	if (len(worstNet.layers) > len(betterNet.layers)){hiddenLayerCount =len(worstNet.layers)}

	hiddenLayers := make([][]node,hiddenLayerCount)

	for _,nodeGen := range bestNetNodes{
		worstNodeExists,worstLayer,_,worstNode := worstNet.getNodeByGeneticMarker(nodeGen)
		if (worstLayer!=0 && worstLayer!= len(worstNet.layers)-1){
			if (worstNodeExists && rand.Float64()<0.5){
				hiddenLayers[worstLayer] = append(hiddenLayers[worstLayer], worstNode)
			}else{
				_,layer,_,node := betterNet.getNodeByGeneticMarker(nodeGen)
				hiddenLayers[layer] = append(hiddenLayers[layer], node)
			}
		}
	}
	// Remove unused layers
	for i:=0;i<len(hiddenLayers);i++{
		if (len(hiddenLayers[i])==0){
			hiddenLayers = append(hiddenLayers[:i],hiddenLayers[i+1:]...)
			i--
		}
	}

	newNet.layers = append(newNet.layers, hiddenLayers...)

	// Insert Last Row
	newNet.layers = append(newNet.layers,[]node{})
	newNetLayerLen := len(newNet.layers)-1
	for i:=0;i<len(net1.layers[len(net1.layers)-1]);i++{
		if (rand.Float64()<0.5){
			newNet.layers[newNetLayerLen] = append(newNet.layers[newNetLayerLen],betterNet.layers[len(betterNet.layers)-1][i])
		}else{
			newNet.layers[newNetLayerLen] = append(newNet.layers[newNetLayerLen],worstNet.layers[len(worstNet.layers)-1][i])
		}
	}

	// Input new conns
	for _,conn := range betterNet.connections{
		chosenCon := conn
		exists,worstConn := worstNet.getConnByGeneticMarker(conn.geneticMarker)
		if (exists && rand.Float64()<0.5){
			chosenCon = worstConn
		}
		fromNodeExists,fromNodePosY,fromNodePosX,_ := newNet.getNodeByGeneticMarker(chosenCon.fromNode.geneticMarker)
		toNodeExists,toNodePosY,toNodePosX,_ := newNet.getNodeByGeneticMarker(chosenCon.toNode.geneticMarker)
		if (fromNodeExists && toNodeExists){	
			recursive := false
			if (fromNodePosY>toNodePosY || (fromNodePosY==toNodePosY && fromNodePosX>toNodePosX)){
				recursive = true
			}
			newNet.addConnection(connection{
				fromNode: pos{
					x:fromNodePosX,
					y:fromNodePosY,
					geneticMarker:chosenCon.fromNode.geneticMarker,
				},
				toNode: pos{
					x:toNodePosX,
					y:toNodePosY,
					geneticMarker:chosenCon.toNode.geneticMarker,
				},
				weight: chosenCon.weight,
				geneticMarker: chosenCon.geneticMarker,
				isRecursive:recursive,
				isActive:chosenCon.isActive,
			})
		}
	}

	// fmt.Printf("NewNetConns: %d\t BestNetConns: %d\t WorstNetConns: %d\n",len(newNet.connections),len(bestNet.connections),len(worstNet.connections))

	return newNet
}

func (n *neat) DrawNets(){
	for _,family := range n.families{
		netNum := 1
		for _,net := range family.nets{
			net.DrawNet("netPNGs/"+net.getGenotype()+"-"+strconv.Itoa(netNum))
			netNum++
		}
	}
}

func PrintConns(conns []connection){
	for _,conn := range conns{
		fmt.Printf(" (%d:%d->%d:%d) ",conn.fromNode.y,conn.fromNode.x,conn.toNode.y,conn.toNode.x)
	}
	fmt.Println("")
}

func (n *neat) countNets() int{
	var nets int
	for _,fam := range n.families{
		nets+=len(fam.nets)
	}
	return nets
}