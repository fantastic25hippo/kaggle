package qualify

import (
	"math"

	"github.com/fantastic25hippo/kaggle/internal/vmutil"
)

type KernelStat = vmutil.KernelStat
type NsysSummary = vmutil.NsysSummary

// ParseNsysGPUTraceCSV delegates to internal/vmutil.
func ParseNsysGPUTraceCSV(raw string, decodeSteps int) (*NsysSummary, error) {
	return vmutil.ParseNsysGPUTraceCSV(raw, decodeSteps)
}

// ParseNsysAPISumCSV delegates to internal/vmutil.
func ParseNsysAPISumCSV(raw string, s *NsysSummary, decodeSteps int) error {
	return vmutil.ParseNsysAPISumCSV(raw, s, decodeSteps)
}

// ParseNsysMemSizeCSV delegates to internal/vmutil.
func ParseNsysMemSizeCSV(raw string, s *NsysSummary) error {
	return vmutil.ParseNsysMemSizeCSV(raw, s)
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
