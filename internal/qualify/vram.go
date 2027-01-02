package qualify

import "github.com/fantastic25hippo/kaggle/internal/vmutil"

// ParsePeakVRAMPerGPU delegates to internal/vmutil.
func ParsePeakVRAMPerGPU(raw string) ([]int, error) {
	return vmutil.ParsePeakVRAMPerGPU(raw)
}
