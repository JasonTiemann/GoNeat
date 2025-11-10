package GoNeat

func getAverage(avgList []float64) float64{
	avg := 0.0
	for _,item := range avgList{
		avg += item/len(avgList)
	}
	return avg
}

