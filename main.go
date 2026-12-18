package main

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"time"
)

// BenchResult holds evaluation metrics for a single KV-cache compression policy.
type BenchResult struct {
	MethodName string
	RecallPct  float64
	CosineSim  float64
	RelL2Err   float64
	TimeMs     float64
}

func dotProduct(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func normL2(a []float64) float64 {
	return math.Sqrt(dotProduct(a, a))
}

func normalizeVec(a []float64) {
	n := normL2(a)
	if n > 1e-12 {
		inv := 1.0 / n
		for i := range a {
			a[i] *= inv
		}
	}
}

func softplus(x float64) float64 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return math.Exp(x)
	}
	return math.Log1p(math.Exp(x))
}

func softmaxRow(logits []float64) []float64 {
	maxV := logits[0]
	for _, v := range logits[1:] {
		if v > maxV {
			maxV = v
		}
	}
	probs := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		e := math.Exp(v - maxV)
		probs[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range probs {
		probs[i] *= inv
	}
	return probs
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func topMIndices(scores []float64, m int) []int {
	type pair struct {
		idx int
		val float64
	}
	arr := make([]pair, len(scores))
	for i, s := range scores {
		arr[i] = pair{idx: i, val: s}
	}
	sort.Slice(arr, func(i, j int) bool {
		return arr[i].val > arr[j].val
	})
	if m > len(arr) {
		m = len(arr)
	}
	res := make([]int, m)
	for i := 0; i < m; i++ {
		res[i] = arr[i].idx
	}
	sort.Ints(res)
	return res
}

// generateLongContext creates a synthetic long-context attention workload:
// - seqLen background keys with skewed topical redundancy (repetitive boilerplate clusters)
// - numNeedles rare critical facts ("needles") embedded across context depths
// - numQueries queries attending to specific needles plus shared background context
func generateLongContext(seqLen, numQueries, dim, numNeedles int, seed int64) ([][]float64, [][]float64, [][]float64, []int) {
	rng := rand.New(rand.NewSource(seed))

	const numTopics = 12
	topics := make([][]float64, numTopics)
	for t := 0; t < numTopics; t++ {
		topics[t] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			topics[t][d] = rng.NormFloat64()
		}
		normalizeVec(topics[t])
	}

	K := make([][]float64, seqLen)
	V := make([][]float64, seqLen)
	for j := 0; j < seqLen; j++ {
		var topicID int
		if rng.Float64() < 0.70 {
			topicID = rng.Intn(3)
		} else {
			topicID = 3 + rng.Intn(numTopics-3)
		}
		K[j] = make([]float64, dim)
		V[j] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			K[j][d] = topics[topicID][d] + 0.30*rng.NormFloat64()
			V[j][d] = 0.5*topics[topicID][d] + 0.25*rng.NormFloat64()
		}
		normalizeVec(K[j])
	}

	needlePositions := make([]int, numNeedles)
	needleVecs := make([][]float64, numNeedles)
	startPos := int(0.05 * float64(seqLen))
	endPos := int(0.92 * float64(seqLen))
	step := (endPos - startPos) / maxInt(1, numNeedles-1)

	for i := 0; i < numNeedles; i++ {
		pos := startPos + i*step
		if pos >= seqLen {
			pos = seqLen - 1
		}
		needlePositions[i] = pos
		needleVecs[i] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			needleVecs[i][d] = rng.NormFloat64()
		}
		normalizeVec(needleVecs[i])

		for d := 0; d < dim; d++ {
			K[pos][d] = needleVecs[i][d]
			V[pos][d] = 4.0 * needleVecs[i][d]
		}
	}

	Q := make([][]float64, numQueries)
	for q := 0; q < numQueries; q++ {
		targetNeedle := q % numNeedles
		bgTopic := q % 3
		Q[q] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			Q[q][d] = 0.72*needleVecs[targetNeedle][d] + 0.55*topics[bgTopic][d] + 0.15*rng.NormFloat64()
		}
		normalizeVec(Q[q])
	}

	return Q, K, V, needlePositions
}

// compressH2O implements Heavy-Hitter Oracle (cumulative Softmax attention importance).
func compressH2O(Q, K [][]float64, budget int, logitScale float64) []int {
	T, N, dim := len(Q), len(K), len(Q[0])
	invSqrtD := logitScale / math.Sqrt(float64(dim))
	imp := make([]float64, N)

	logits := make([]float64, N)
	for t := 0; t < T; t++ {
		for j := 0; j < N; j++ {
			logits[j] = dotProduct(Q[t], K[j]) * invSqrtD
		}
		probs := softmaxRow(logits)
		for j := 0; j < N; j++ {
			imp[j] += probs[j]
		}
	}
	return topMIndices(imp, budget)
}

// compressSnapKV implements SnapKV-style max-pooled Softmax attention with 1D local window smoothing.
func compressSnapKV(Q, K [][]float64, budget int, logitScale float64) []int {
	T, N, dim := len(Q), len(K), len(Q[0])
	invSqrtD := logitScale / math.Sqrt(float64(dim))
	pooled := make([]float64, N)

	logits := make([]float64, N)
	for t := 0; t < T; t++ {
		for j := 0; j < N; j++ {
			logits[j] = dotProduct(Q[t], K[j]) * invSqrtD
		}
		probs := softmaxRow(logits)
		for j := 0; j < N; j++ {
			if probs[j] > pooled[j] {
				pooled[j] = probs[j]
			}
		}
	}

	smoothed := make([]float64, N)
	for j := 0; j < N; j++ {
		sum, cnt := 0.0, 0.0
		for w := j - 2; w <= j+2; w++ {
			if w >= 0 && w < N {
				sum += pooled[w]
				cnt += 1.0
			}
		}
		smoothed[j] = sum / cnt
	}
	return topMIndices(smoothed, budget)
}

// compressSinkhorn implements entropic Sinkhorn KV-cache compression with fixed temperature eps = 0.08.
func compressSinkhorn(Q, K [][]float64, budget int, logitScale float64) []int {
	T, N, dim := len(Q), len(K), len(Q[0])
	invSqrtD := logitScale / math.Sqrt(float64(dim))
	const eps = 0.08

	Kmat := make([][]float64, T)
	for t := 0; t < T; t++ {
		Kmat[t] = make([]float64, N)
		minC := math.Inf(1)
		for j := 0; j < N; j++ {
			c := softplus(-dotProduct(Q[t], K[j]) * invSqrtD)
			Kmat[t][j] = c
			if c < minC {
				minC = c
			}
		}
		for j := 0; j < N; j++ {
			Kmat[t][j] = math.Exp(-(Kmat[t][j] - minC) / eps)
		}
	}

	u := make([]float64, T)
	v := make([]float64, N)
	for t := 0; t < T; t++ {
		u[t] = 1.0 / float64(T)
	}
	for j := 0; j < N; j++ {
		v[j] = 1.0 / float64(N)
	}

	for iter := 0; iter < 8; iter++ {
		for j := 0; j < N; j++ {
			s := 0.0
			for t := 0; t < T; t++ {
				s += Kmat[t][j] * u[t]
			}
			v[j] = (1.0 / float64(N)) / math.Max(s, 1e-15)
		}
		for t := 0; t < T; t++ {
			s := 0.0
			for j := 0; j < N; j++ {
				s += Kmat[t][j] * v[j]
			}
			u[t] = (1.0 / float64(T)) / math.Max(s, 1e-15)
		}
	}

	imp := make([]float64, N)
	for t := 0; t < T; t++ {
		for j := 0; j < N; j++ {
			imp[j] += u[t] * Kmat[t][j] * v[j]
		}
	}
	return topMIndices(imp, budget)
}

// compressKronKirchhoffOrder implements scale-invariant Kron-Kirchhoff KV-cache reduction
// of general dissipation order k > 1 (conductance G_tj = c_tj^(-1/(k-1)), zero temperature tuning).
func compressKronKirchhoffOrder(Q, K [][]float64, budget int, logitScale, kOrder float64) []int {
	T, N, dim := len(Q), len(K), len(Q[0])
	invSqrtD := logitScale / math.Sqrt(float64(dim))
	const delta = 1e-4
	pExp := 1.0 / (kOrder - 1.0)

	effConductance := make([]float64, N)
	rowG := make([]float64, N)

	for t := 0; t < T; t++ {
		sumG := 0.0
		for j := 0; j < N; j++ {
			c := softplus(-dotProduct(Q[t], K[j])*invSqrtD) + delta
			g := math.Pow(c, -pExp)
			rowG[j] = g
			sumG += g
		}
		invSum := 1.0 / sumG
		for j := 0; j < N; j++ {
			p := rowG[j] * invSum
			if p > effConductance[j] {
				effConductance[j] = p
			}
		}
	}
	return topMIndices(effConductance, budget)
}

// compressKronKirchhoff implements our canonical dissipation order k = 1.5 (p = 2 => G_tj = c_tj^(-2)).
func compressKronKirchhoff(Q, K [][]float64, budget int, logitScale float64) []int {
	return compressKronKirchhoffOrder(Q, K, budget, logitScale, 1.5)
}

func evaluateCompression(
	methodName string,
	Q, K, V [][]float64,
	selected []int,
	needles []int,
	logitScale float64,
	elapsedMs float64,
) BenchResult {
	T, dim := len(Q), len(Q[0])
	invSqrtD := logitScale / math.Sqrt(float64(dim))

	needleSet := make(map[int]bool, len(needles))
	for _, pos := range needles {
		needleSet[pos] = true
	}
	hits := 0
	for _, idx := range selected {
		if needleSet[idx] {
			hits++
		}
	}
	recall := 100.0 * float64(hits) / float64(len(needles))

	cosSum := 0.0
	l2RelSum := 0.0

	for t := 0; t < T; t++ {
		fullLogits := make([]float64, len(K))
		for j := range K {
			fullLogits[j] = dotProduct(Q[t], K[j]) * invSqrtD
		}
		fullProbs := softmaxRow(fullLogits)
		fullOut := make([]float64, dim)
		for j, p := range fullProbs {
			for d := 0; d < dim; d++ {
				fullOut[d] += p * V[j][d]
			}
		}

		subLogits := make([]float64, len(selected))
		for sIdx, origIdx := range selected {
			subLogits[sIdx] = dotProduct(Q[t], K[origIdx]) * invSqrtD
		}
		subProbs := softmaxRow(subLogits)
		subOut := make([]float64, dim)
		for sIdx, p := range subProbs {
			origIdx := selected[sIdx]
			for d := 0; d < dim; d++ {
				subOut[d] += p * V[origIdx][d]
			}
		}

		dot := dotProduct(fullOut, subOut)
		nFull := normL2(fullOut)
		nSub := normL2(subOut)
		cosSum += dot / math.Max(1e-12, nFull*nSub)

		diff := make([]float64, dim)
		for d := 0; d < dim; d++ {
			diff[d] = fullOut[d] - subOut[d]
		}
		l2RelSum += normL2(diff) / math.Max(1e-12, nFull)
	}

	return BenchResult{
		MethodName: methodName,
		RecallPct:  recall,
		CosineSim:  cosSum / float64(T),
		RelL2Err:   l2RelSum / float64(T),
		TimeMs:     elapsedMs,
	}
}

func runBenchmarkScenario(title string, seqLen, budget, numQueries, dim, numNeedles int, logitScale float64) {
	Q, K, V, needles := generateLongContext(seqLen, numQueries, dim, numNeedles, 42)

	fmt.Printf("\n%s\n", title)
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-32s | %-14s | %-14s | %-14s | %-12s\n",
		"KV-Cache Compression Method", "Needle Recall", "Cosine Sim", "Rel L2 Error", "Runtime")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	type runner struct {
		name string
		fn   func([][]float64, [][]float64, int, float64) []int
	}
	methods := []runner{
		{"H2O (Heavy-Hitter Oracle)", compressH2O},
		{"SnapKV (Window Pooling)", compressSnapKV},
		{"Entropic Sinkhorn (eps=0.08)", compressSinkhorn},
		{"Kron-Kirchhoff (Ours, k=1.5)", compressKronKirchhoff},
	}

	for _, m := range methods {
		t0 := time.Now()
		sel := m.fn(Q, K, budget, logitScale)
		ms := float64(time.Since(t0).Microseconds()) / 1000.0
		res := evaluateCompression(m.name, Q, K, V, sel, needles, logitScale, ms)
		fmt.Printf("%-32s | %12.1f%% | %14.4f | %14.4f | %9.1f ms\n",
			res.MethodName, res.RecallPct, res.CosineSim, res.RelL2Err, res.TimeMs)
	}
	fmt.Println("===================================================================================================")
}

func main() {
	fmt.Println("===================================================================================================")
	fmt.Println("  KRON-KIRCHHOFF LONG-CONTEXT KV-CACHE COMPRESSION & NEEDLE-IN-A-HAYSTACK BENCHMARK (PURE GO)")
	fmt.Println("===================================================================================================")

	runBenchmarkScenario("[SCENARIO 1] 16k Context -> 3% KV Budget (N=16384, M=490, Needles=64, Scale=10.0)", 16384, 490, 64, 64, 64, 10.0)
	runBenchmarkScenario("[SCENARIO 2] 32k Context -> 2% KV Budget (N=32768, M=655, Needles=64, Scale=12.0)", 32768, 655, 64, 64, 64, 12.0)
	runBenchmarkScenario("[SCENARIO 3] Extreme Logit Scale-Invariance (N=16384, M=490, Scale=60.0, Zero Retuning)", 16384, 490, 64, 64, 64, 60.0)

	// Scenario 4: Dissipation Order Ablation Study (k = 2.0 vs k = 1.5 vs k = 1.25 vs k = 1.1)
	Q4, K4, V4, needles4 := generateLongContext(16384, 64, 64, 64, 42)
	fmt.Println("\n[SCENARIO 4] Dissipation Order Ablation Study (N=16384, M=490, Needles=64, Scale=10.0)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-32s | %-14s | %-14s | %-14s | %-12s\n",
		"Dissipation Order k", "Needle Recall", "Cosine Sim", "Rel L2 Error", "Runtime")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	for _, kVal := range []float64{2.0, 1.5, 1.25, 1.1} {
		label := fmt.Sprintf("Kron-Kirchhoff (k=%.2f, p=%.1f)", kVal, 1.0/(kVal-1.0))
		t0 := time.Now()
		sel := compressKronKirchhoffOrder(Q4, K4, 490, 10.0, kVal)
		ms := float64(time.Since(t0).Microseconds()) / 1000.0
		res := evaluateCompression(label, Q4, K4, V4, sel, needles4, 10.0, ms)
		fmt.Printf("%-32s | %12.1f%% | %14.4f | %14.4f | %9.1f ms\n",
			res.MethodName, res.RecallPct, res.CosineSim, res.RelL2Err, res.TimeMs)
	}
	fmt.Println("===================================================================================================")
}
