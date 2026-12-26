package collect

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

type DmonMetric struct {
	Avg  float64 `json:"avg"`
	Peak float64 `json:"peak"`
}

type DmonAsymmetry struct {
	PowerDeltaW float64 `json:"power_delta_w"`
	TempDeltaC  float64 `json:"temp_delta_c"`
	SMDeltaPct  float64 `json:"sm_delta_pct"`
}

type DmonSummary struct {
	Samples       int           `json:"samples"`
	ActiveDutyPct float64       `json:"active_duty_pct"`
	SM            DmonMetric    `json:"sm"`
	Mem           DmonMetric    `json:"mem"`
	Pwr           DmonMetric    `json:"pwr"`
	PClk          DmonMetric    `json:"pclk"`
	MClk          DmonMetric    `json:"mclk"`
	GTemp         DmonMetric    `json:"gtemp"`
	RxPCI         DmonMetric    `json:"rxpci"`
	TxPCI         DmonMetric    `json:"txpci"`
	Asymmetry     DmonAsymmetry `json:"asymmetry"`
}

type dmonSample struct {
	gpu   int
	sm    float64
	mem   float64
	pwr   float64
	pclk  float64
	mclk  float64
	gtemp float64
	rxpci float64
	txpci float64
}

// ParseDmon parses `nvidia-smi dmon -s puctm` output using header-driven column
// mapping so extra CUDA 13 columns (e.g. jpg/ofa) never shift metric offsets.
func ParseDmon(raw string, activeSMThreshold float64) (active, overall DmonSummary, err error) {
	if activeSMThreshold <= 0 {
		activeSMThreshold = 10
	}
	colMap := map[string]int{}
	var all []dmonSample
	var act []dmonSample

	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "#") {
			fields := strings.Fields(strings.TrimPrefix(line, "#"))
			if len(fields) == 0 {
				continue
			}
			// Skip units line (e.g. "Idx W C % ...").
			if strings.EqualFold(fields[0], "Idx") {
				continue
			}
			if strings.EqualFold(fields[0], "gpu") || slicesHasHeader(fields) {
				clear(colMap)
				for i, name := range fields {
					colMap[strings.ToLower(name)] = i
				}
			}
			continue
		}
		fields := strings.Fields(line)
		if len(colMap) == 0 {
			return DmonSummary{}, DmonSummary{}, fmt.Errorf("dmon output missing header line")
		}
		// Handle optional leading Date/Time columns when -o DT is used.
		offset := 0
		if gpuIdx, ok := colMap["gpu"]; ok && gpuIdx == 0 && len(fields) > len(colMap) {
			offset = len(fields) - len(colMap)
		}
		gpuVal, ok := parseDmonFloat(fields, colMap, "gpu", offset)
		if !ok {
			continue
		}
		s := dmonSample{gpu: int(gpuVal)}
		s.sm, _ = parseDmonFloat(fields, colMap, "sm", offset)
		s.mem, _ = parseDmonFloat(fields, colMap, "mem", offset)
		s.pwr, _ = parseDmonFloat(fields, colMap, "pwr", offset)
		s.pclk, _ = parseDmonFloat(fields, colMap, "pclk", offset)
		s.mclk, _ = parseDmonFloat(fields, colMap, "mclk", offset)
		s.gtemp, _ = parseDmonFloat(fields, colMap, "gtemp", offset)
		s.rxpci, _ = parseDmonFloat(fields, colMap, "rxpci", offset)
		s.txpci, _ = parseDmonFloat(fields, colMap, "txpci", offset)
		all = append(all, s)
		if s.sm >= activeSMThreshold {
			act = append(act, s)
		}
	}
	if len(all) == 0 {
		return DmonSummary{}, DmonSummary{}, fmt.Errorf("no valid dmon samples found")
	}
	duty := 100.0 * float64(len(act)) / float64(len(all))
	overall = summarizeSamples(all, duty)
	if len(act) > 0 {
		active = summarizeSamples(act, 100.0)
	}
	return active, overall, nil
}

func slicesHasHeader(fields []string) bool {
	for _, f := range fields {
		lf := strings.ToLower(f)
		if lf == "sm" || lf == "pwr" || lf == "rxpci" {
			return true
		}
	}
	return false
}

func parseDmonFloat(fields []string, colMap map[string]int, col string, offset int) (float64, bool) {
	idx, ok := colMap[col]
	if !ok {
		return 0, false
	}
	idx += offset
	if idx < 0 || idx >= len(fields) {
		return 0, false
	}
	tok := fields[idx]
	if tok == "-" || tok == "N/A" {
		return 0, false
	}
	v, err := strconv.ParseFloat(tok, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

func summarizeSamples(samples []dmonSample, duty float64) DmonSummary {
	var (
		smSum, memSum, pwrSum, pclkSum, mclkSum, gtempSum, rxSum, txSum     float64
		smPk, memPk, pwrPk, pclkPk, mclkPk, gtempPk, rxPk, txPk             float64
		perGPUPwr, perGPUTemp, perGPUSM                                      = map[int][]float64{}, map[int][]float64{}, map[int][]float64{}
	)
	for _, s := range samples {
		smSum += s.sm
		memSum += s.mem
		pwrSum += s.pwr
		pclkSum += s.pclk
		mclkSum += s.mclk
		gtempSum += s.gtemp
		rxSum += s.rxpci
		txSum += s.txpci
		smPk = max(smPk, s.sm)
		memPk = max(memPk, s.mem)
		pwrPk = max(pwrPk, s.pwr)
		pclkPk = max(pclkPk, s.pclk)
		mclkPk = max(mclkPk, s.mclk)
		gtempPk = max(gtempPk, s.gtemp)
		rxPk = max(rxPk, s.rxpci)
		txPk = max(txPk, s.txpci)
		perGPUPwr[s.gpu] = append(perGPUPwr[s.gpu], s.pwr)
		perGPUTemp[s.gpu] = append(perGPUTemp[s.gpu], s.gtemp)
		perGPUSM[s.gpu] = append(perGPUSM[s.gpu], s.sm)
	}
	n := float64(len(samples))
	return DmonSummary{
		Samples:       len(samples),
		ActiveDutyPct: round2(duty),
		SM:            DmonMetric{Avg: round2(smSum / n), Peak: round2(smPk)},
		Mem:           DmonMetric{Avg: round2(memSum / n), Peak: round2(memPk)},
		Pwr:           DmonMetric{Avg: round2(pwrSum / n), Peak: round2(pwrPk)},
		PClk:          DmonMetric{Avg: round2(pclkSum / n), Peak: round2(pclkPk)},
		MClk:          DmonMetric{Avg: round2(mclkSum / n), Peak: round2(mclkPk)},
		GTemp:         DmonMetric{Avg: round2(gtempSum / n), Peak: round2(gtempPk)},
		RxPCI:         DmonMetric{Avg: round2(rxSum / n), Peak: round2(rxPk)},
		TxPCI:         DmonMetric{Avg: round2(txSum / n), Peak: round2(txPk)},
		Asymmetry: DmonAsymmetry{
			PowerDeltaW: round2(gpuSpread(perGPUPwr)),
			TempDeltaC:  round2(gpuSpread(perGPUTemp)),
			SMDeltaPct:  round2(gpuSpread(perGPUSM)),
		},
	}
}

func gpuSpread(byGPU map[int][]float64) float64 {
	if len(byGPU) < 2 {
		return 0
	}
	minAvg, maxAvg := math.MaxFloat64, -math.MaxFloat64
	for _, vals := range byGPU {
		if len(vals) == 0 {
			continue
		}
		sum := 0.0
		for _, v := range vals {
			sum += v
		}
		avg := sum / float64(len(vals))
		if avg < minAvg {
			minAvg = avg
		}
		if avg > maxAvg {
			maxAvg = avg
		}
	}
	if maxAvg < minAvg {
		return 0
	}
	return maxAvg - minAvg
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
