package GoNeat

import(
	"fmt"
	"sort"
	"strconv"
	"github.com/fogleman/gg"
	"math/rand"
)

type pos struct{
	x int
	y int
	geneticMarker int
}

type connection struct{
	fromNode pos
	toNode pos
	weight float64
	geneticMarker int
	isRecursive bool
	isActive bool
}

type recursiveData struct{
	toNode pos
	value float64
}

type Net struct{
	layers[][]node // Input [Hidden] Output

	fitness float64

	connections []connection
	recursiveDataList []recursiveData
}

func (n *Net) addConnection(newConn connection){
	n.connections = append(n.connections,newConn)
	n.sortConnections()
}

func (n *Net) connectionExists(testConn connection) bool{
	for i:=0;i<len(n.connections);i++{
		if (n.connections[i].fromNode.geneticMarker==testConn.fromNode.geneticMarker && n.connections[i].toNode.geneticMarker==testConn.toNode.geneticMarker){
			return true
		}
	}
	return false
}

func (n *Net) nodeExists(geneticMarker int) bool{
	for row:=0;row<len(n.layers);row++{
		for node:=0;node<len(n.layers[row]);node++{
			if (n.layers[row][node].geneticMarker==geneticMarker){
				return true
			}
		}
	}
	return false
}

func (n *Net) getGenotype() string{
	var genotype string
	for i:=0;i<len(n.connections);i++{
		if (i!=0){genotype+="|"}
		genotype += strconv.Itoa(n.connections[i].geneticMarker)
	}
	return genotype
}

func (n *Net) getShape() string{
	var shape string
	for i:=0;i<len(n.layers);i++{
		if (i != 0){shape+=" "}
		shape += strconv.Itoa(len(n.layers[i]))
	}
	return shape
}



func (n *Net) clearNodes(){
	for y:=0;y<len(n.layers);y++{
		for x:=0;x<len(n.layers[y]);x++{
			n.layers[y][x].clear()
		}
	}
}

func (n *Net) Reset(){
	n.recursiveDataList = []recursiveData{}
}

func (n *Net) Activate(input []float64) []float64{
	if (len(input) != len(n.layers[0])){panic(fmt.Sprintf("Error: Input array length (%d) and First Layer length (%d) do not match",len(input),len(n.layers[0])))}
	// Set Recurrent Values
	for _,recursiveData := range n.recursiveDataList{
		n.layers[recursiveData.toNode.y][recursiveData.toNode.x].add(recursiveData.value)
	}
	n.recursiveDataList = []recursiveData{}
	// Set Input Layers
	for i:=0;i<len(input);i++{
		n.layers[0][i].add(input[i])
	}
	for _,connection := range n.connections{
		// If Connection is active
		if(connection.isActive){
			// If recursive connection
			if (connection.isRecursive){
					n.recursiveDataList = append(n.recursiveDataList,recursiveData{
						toNode:pos{
							x:connection.toNode.x,
							y:connection.toNode.y,
						},
						value:n.layers[connection.fromNode.y][connection.fromNode.x].activate()*connection.weight,
					})
			}else{
				n.layers[connection.toNode.y][connection.toNode.x].add(n.layers[connection.fromNode.y][connection.fromNode.x].activate()*connection.weight)	
			}
		}
	}
	var output []float64
	for _,node := range n.layers[len(n.layers)-1]{
		output = append(output,node.activate())
	}
	n.clearNodes()
	return output
}

func (n *Net) mutate(connectionMutateChance,connectionResetChance,connectionDeactivateChance float64){
	// Mutate Connections Weights
	for i:=0;i<len(n.connections);i++{
		if (rand.Float64()<connectionMutateChance){
			if (rand.Float64()<connectionResetChance){
				n.connections[i].weight = (rand.Float64()*4) - 2
			}else{
				n.connections[i].weight += rand.Float64()-0.5
			}
		}
	}

	// Mutate Connection Active
	for (rand.Float64()<connectionDeactivateChance && len(n.connections)>0){
		connToToggle := rand.Intn(len(n.connections))
		n.connections[connToToggle].isActive = !n.connections[connToToggle].isActive
	}
}

type connectionList []connection

func (c connectionList) Len() int {
	return len(c)
}
func (c connectionList) Swap(i int, j int) {
	c[i], c[j] = c[j], c[i]
}
func (c connectionList) Less(i int, j int) bool{
	if (c[i].fromNode.y > c[j].fromNode.y){
		return false
	}else if (c[i].fromNode.x > c[j].fromNode.x){
		return false
	}
	return true
}

func (n *Net) sortConnections(){
	sort.Sort(connectionList(n.connections))
}

func (n *Net) Print(showConns bool){
	var layerLens []int
	var connections []string
	for _, layer:= range n.layers{
		layerLens = append(layerLens,len(layer))
	}
	fmt.Print("Net: ",layerLens,"\n")
	if (showConns){
		for _,conn := range n.connections{
			connections = append(connections,fmt.Sprintf("%d:%d->%d:%d",conn.fromNode.y,conn.fromNode.x,conn.toNode.y,conn.toNode.x))
		}
		fmt.Println("Conns: ",connections)
	}
}

func (n *Net) toString() string{
	layerLens:="[ "
	for _, layer:= range n.layers{
		layerLens += strconv.Itoa(len(layer))+" "
	}
	layerLens+="]"
	return layerLens
}

func (n *Net) DrawNet(fileName string){
	layers := len(n.layers)
	largestLayer := len(n.layers[0])
	for i:=1;i<layers;i++{
		if (len(n.layers[i])>largestLayer){
			largestLayer = len(n.layers[i])
		}
	}
	var nodePositions [][]pos
	dc := gg.NewContext(50*(largestLayer+1), 50*(layers+1))
	for row:=1;row<=layers;row++{
		spaceBetweenNodes := (50*(largestLayer+1))/(len(n.layers[row-1])+1)
		var layer []pos
		for node:=1;node<=len(n.layers[row-1]);node++{
			dc.SetRGB(120, 195, 125)
			// if (n.layers[row-1][node-1].isActive){dc.SetRGB(55, 220, 240)}
			dc.DrawCircle(float64(node*spaceBetweenNodes), float64(50*row), float64(15))
			layer = append(layer,pos{
				x:int(node*spaceBetweenNodes),
				y:int(50*row),
			})
		}
		nodePositions = append(nodePositions, layer)
	}
	dc.SetRGB(250, 100, 250)
	dc.Fill()
	dc.SetLineWidth(float64(2))
	for _,connection := range n.connections{
		dc.SetRGB(180, 180, 180)
		if (connection.isActive){dc.SetRGB(55, 220, 240)}
		fromPos := nodePositions[connection.fromNode.y][connection.fromNode.x]
		toPos := nodePositions[connection.toNode.y][connection.toNode.x]
		fromX := float64(fromPos.x)
		fromY := float64(fromPos.y)
		toX := float64(toPos.x)
		toY := float64(toPos.y)
		dc.DrawLine(fromX,fromY,toX,toY)
		dc.Stroke()
		dc.DrawCircle(toX,toY, float64(5))
		dc.Fill()
	}
	dc.SavePNG(fileName+".png")
}

func (n *Net) nodeCount() int{
	var nodes int
	for i:=0;i<len(n.layers);i++{
		nodes+=len(n.layers[i])
	}
	return nodes
}

func (n Net) Copy() Net{
	var newNet Net
	for _,row := range n.layers{
		var newRow []node
		for _,currNode := range row{
			newRow = append(newRow,node{
				// bias:currNode.bias,
				activationFunc:currNode.activationFunc,
				// isActive:currNode.isActive,
				geneticMarker:currNode.geneticMarker,
			})
		}
		newNet.layers = append(newNet.layers,newRow)
	}
	newNet.fitness = n.fitness
	newNet.connections = append([]connection{}, n.connections...)
	return newNet
}

func (n *Net) checkConns(){
	for _,conn := range n.connections{
		if (conn.fromNode.x >= len(n.layers[conn.fromNode.y])){
			panic("FromNode Does Not Exist")
		}
		if (conn.toNode.x >= len(n.layers[conn.toNode.y])){
			panic("ToNode Does Not Exist")
		}
	}
}

func (n *Net) removeConn(conn connection){
	remove := -1
	for i:=0;i<len(n.connections);i++{
		if (n.connections[i].fromNode==conn.fromNode && n.connections[i].toNode==conn.toNode){
			remove = i
			break
		}
	}
	if (remove != -1){
		n.connections = append(n.connections[:remove],n.connections[remove+1:]...)
	}
}

func (n *Net) getNodeByGeneticMarker(genMark int) (bool,int,int,node){
	for layer:=0;layer<len(n.layers);layer++{
		for position:=0;position<len(n.layers[layer]);position++{
			if (n.layers[layer][position].geneticMarker == genMark){
				return true, layer, position, n.layers[layer][position];
			}
		}
	}
	return false, 0, 0, node{};
}
func (n *Net) getConnByGeneticMarker(genMark int) (bool,connection){
	for _,conn := range n.connections{
		if (conn.geneticMarker == genMark){
			return true, conn;
		}
	}
	return false, connection{};
}

func (n *Net) getGeneticNumbers() []int{
	var genNums []int
	for _,layer := range n.layers{
		for _,currNode := range layer{
			genNums = append(genNums,currNode.geneticMarker)
		}
	}
	return genNums
}

func (n *Net) clean() Net{
	// Clear out non-active conns
	for conn:=0;conn<len(n.connections);conn++{
		if (!n.connections[conn].isActive){
			n.connections = append(n.connections[:conn],n.connections[conn+1:]...)
			conn--
		}
	}
	// Get rid of nodes that have no connections
	for row:=1;row<len(n.layers)-1;row++{
		for node:=0;node<len(n.layers[row]);node++{
			isConnected := false
			for _, conn := range n.connections{
				if (conn.fromNode.geneticMarker == n.layers[row][node].geneticMarker || conn.toNode.geneticMarker == n.layers[row][node].geneticMarker){
					isConnected = true
					break
				}
			}
			if (!isConnected){
				n.layers[row] = append(n.layers[row][:node],n.layers[row][node+1:]...)
				node--
			}
		}
		if (len(n.layers[row])==0){
			n.layers = append(n.layers[:row],n.layers[row+1:]...)
			row--
		}
	}
	return n.Copy()
}