package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

var (
	diagLineRe     = regexp.MustCompile(`(?i)n_threads|flash|\bfa\b|quant|fallback|error|warn|fail|split|tensor|layer|nccl|graph|reused|offload`)
	redactKaggleRe = regexp.MustCompile(`/k/[0-9A-Za-z_-]+/[^/\s"']+`)
	redactGitHubRe = regexp.MustCompile(`(ghp_|github_pat_)[A-Za-z0-9_]+`)
)

func sha256FileHex(p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func verifySHA256(p, want string) bool {
	if want == "" {
		return true
	}
	got, err := sha256FileHex(p)
	if err != nil {
		return false
	}
	return strings.EqualFold(got, want)
}

func verifyModel(p string, meta supervisorMeta) bool {
	fi, err := os.Stat(p)
	if err != nil || !fi.Mode().IsRegular() {
		return false
	}
	if meta.ModelVerifyMode == "fast_size_magic" {
		if meta.ModelSizeBytes > 0 && fi.Size() != meta.ModelSizeBytes {
			return false
		}
		if meta.ModelMagicHex != "" {
			f, err := os.Open(p)
			if err != nil {
				return false
			}
			defer f.Close()
			buf := make([]byte, 4)
			n, err := io.ReadFull(f, buf)
			if err != nil || n != 4 {
				return false
			}
			if !strings.EqualFold(hex.EncodeToString(buf), meta.ModelMagicHex) {
				return false
			}
		}
		return true
	}
	return verifySHA256(p, meta.ModelSHA256)
}

func isRegularFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular()
}

func isExecutableFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular() && fi.Mode()&0o111 != 0
}

func copyFile(src, dst string, mode os.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	_, cErr := io.Copy(out, in)
	if err := out.Close(); err != nil && cErr == nil {
		cErr = err
	}
	if cErr != nil {
		return cErr
	}
	return os.Chmod(dst, mode)
}

func copySharedLibs(srcDir, dstDir string) {
	matches, _ := filepath.Glob(filepath.Join(srcDir, "*.so*"))
	for _, m := range matches {
		if !isRegularFile(m) {
			continue
		}
		dst := filepath.Join(dstDir, filepath.Base(m))
		_ = copyFile(m, dst, 0o644)
	}
	versioned, _ := filepath.Glob(filepath.Join(dstDir, "*.so.*.*"))
	for _, so := range versioned {
		fi, err := os.Stat(so)
		if err != nil || fi.Size() == 0 {
			continue
		}
		base := filepath.Base(so)
		// Strip last two dot-separated components (e.g. libfoo.so.1.2.3 -> libfoo.so.1).
		if i := strings.LastIndexByte(so, '.'); i > 0 {
			if j := strings.LastIndexByte(so[:i], '.'); j > 0 {
				link := so[:j]
				_ = os.Remove(link)
				_ = os.Symlink(base, link)
			}
		}
		if idx := strings.Index(so, ".so."); idx > 0 {
			link := so[:idx] + ".so"
			_ = os.Remove(link)
			_ = os.Symlink(base, link)
		}
	}
}

func downloadURL(url, dst string) error {
	cl := &http.Client{Timeout: 10 * time.Minute}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		resp, err := cl.Get(url)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode != http.StatusOK {
			httpbody.DrainAndClose(resp.Body)
			lastErr = fmt.Errorf("HTTP %d", resp.StatusCode)
			continue
		}
		out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			httpbody.DrainAndClose(resp.Body)
			return err
		}
		_, cErr := io.Copy(out, resp.Body)
		httpbody.DrainAndClose(resp.Body)
		if err := out.Close(); err != nil && cErr == nil {
			cErr = err
		}
		if cErr == nil {
			return nil
		}
		lastErr = cErr
	}
	return lastErr
}

func findExecutableInDir(root, name string) string {
	direct := filepath.Join(root, name)
	if isExecutableFile(direct) {
		return direct
	}
	var found string
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || found != "" {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		if strings.Count(rel, string(os.PathSeparator)) > 3 {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.IsDir() && d.Name() == name && isExecutableFile(p) {
			found = p
		}
		return nil
	})
	return found
}

func resolveEngine(inputRoot, cacheDir string, meta supervisorMeta) (binPath, source string, err error) {
	binName := meta.EngineBinName
	if binName == "" {
		binName = "engine"
	}
	engCache := filepath.Join(cacheDir, "engine")
	cachedBin := filepath.Join(engCache, binName)
	cachedArc := filepath.Join(engCache, "archive.tar.gz")

	if meta.EngineInputBin != "" {
		inBin := filepath.Join(inputRoot, meta.EngineInputBin)
		if isRegularFile(inBin) {
			if !isExecutableFile(cachedBin) || !verifySHA256(cachedBin, meta.EngineBinarySHA256) {
				if cErr := copyFile(inBin, cachedBin, 0o755); cErr != nil {
					return "", "", fmt.Errorf("engine binary copy failed: %w", cErr)
				}
			}
			copySharedLibs(filepath.Dir(inBin), engCache)
			if !verifySHA256(cachedBin, meta.EngineBinarySHA256) {
				return "", "", fmt.Errorf("engine binary sha256 mismatch")
			}
			return cachedBin, "kaggle_input", nil
		}
	}
	if meta.EngineInputArchive != "" {
		inArc := filepath.Join(inputRoot, meta.EngineInputArchive)
		if isRegularFile(inArc) {
			if !verifySHA256(inArc, meta.EngineArchiveSHA256) {
				return "", "", fmt.Errorf("engine archive sha256 mismatch")
			}
			if out, tErr := exec.Command("tar", "-xzf", inArc, "-C", engCache).CombinedOutput(); tErr != nil {
				return "", "", fmt.Errorf("engine archive extract failed: %v: %s", tErr, strings.TrimSpace(string(out)))
			}
			found := findExecutableInDir(engCache, binName)
			if found == "" {
				return "", "", fmt.Errorf("engine binary missing after extract")
			}
			return found, "kaggle_input", nil
		}
	}
	if isExecutableFile(cachedBin) {
		if !verifySHA256(cachedBin, meta.EngineBinarySHA256) {
			return "", "", fmt.Errorf("cached engine sha256 mismatch")
		}
		return cachedBin, "cache", nil
	}
	if meta.EngineHFURL != "" {
		if dErr := downloadURL(meta.EngineHFURL, cachedArc); dErr != nil {
			return "", "", fmt.Errorf("engine download failed: %w", dErr)
		}
		if !verifySHA256(cachedArc, meta.EngineArchiveSHA256) {
			return "", "", fmt.Errorf("downloaded engine archive sha256 mismatch")
		}
		if out, tErr := exec.Command("tar", "-xzf", cachedArc, "-C", engCache).CombinedOutput(); tErr != nil {
			return "", "", fmt.Errorf("engine archive extract failed: %v: %s", tErr, strings.TrimSpace(string(out)))
		}
		found := findExecutableInDir(engCache, binName)
		if found == "" {
			return "", "", fmt.Errorf("engine binary missing after download")
		}
		return found, "hf", nil
	}
	return "", "", fmt.Errorf("no engine artifact source available")
}

func resolveModel(inputRoot, cacheDir string, meta supervisorMeta) (modelPath, source string, err error) {
	fname := meta.ModelFileName
	if fname == "" {
		fname = "model.bin"
	}
	cached := filepath.Join(cacheDir, "models", fname)
	if meta.ModelInputPath != "" {
		inPath := filepath.Join(inputRoot, meta.ModelInputPath)
		if isRegularFile(inPath) {
			if !verifyModel(inPath, meta) {
				return "", "", fmt.Errorf("model verification failed on kaggle_input")
			}
			return inPath, "kaggle_input", nil
		}
	}
	if isRegularFile(cached) {
		if !verifyModel(cached, meta) {
			return "", "", fmt.Errorf("model verification failed on cache")
		}
		return cached, "cache", nil
	}
	if meta.ModelHFURL != "" {
		if dErr := downloadURL(meta.ModelHFURL, cached); dErr != nil {
			return "", "", fmt.Errorf("model download failed: %w", dErr)
		}
		if !verifyModel(cached, meta) {
			return "", "", fmt.Errorf("model verification failed after download")
		}
		return cached, "hf", nil
	}
	return "", "", fmt.Errorf("no model artifact source available")
}

func queryVRAMMiB() []int {
	if _, err := exec.LookPath("nvidia-smi"); err != nil {
		return []int{}
	}
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return []int{}
	}
	vals := []int{}
	for _, line := range strings.Split(string(out), "\n") {
		s := strings.TrimSpace(line)
		if v, convErr := strconv.Atoi(s); convErr == nil {
			vals = append(vals, v)
		}
	}
	return vals
}

func collectStderrTail(errPath string) string {
	raw, err := os.ReadFile(errPath)
	if err != nil || len(raw) == 0 {
		return ""
	}
	var diagLines []string
	for _, ln := range strings.Split(string(raw), "\n") {
		if diagLineRe.MatchString(ln) {
			diagLines = append(diagLines, ln)
			if len(diagLines) >= 40 {
				break
			}
		}
	}
	diag := strings.Join(diagLines, "\n")
	if len(diag) > 1024 {
		diag = diag[:1024]
	}
	tailTxt := string(raw)
	if len(tailTxt) > 3000 {
		tailTxt = tailTxt[len(tailTxt)-3000:]
	}
	out := tailTxt
	if diag != "" && !strings.Contains(tailTxt, diag) {
		out = diag + "\n...\n" + tailTxt
	}
	out = redactKaggleRe.ReplaceAllString(out, "/k/[REDACTED]/[REDACTED]")
	out = redactGitHubRe.ReplaceAllString(out, "[REDACTED]")
	if len(out) > 4096 {
		out = out[:4096]
	}
	return out
}

func writeBootJSON(stateDir string, bs *bootState) ([]byte, error) {
	if bs.VRAMPreMiB == nil {
		bs.VRAMPreMiB = []int{}
	}
	if bs.VRAMPostMiB == nil {
		bs.VRAMPostMiB = []int{}
	}
	data, err := json.Marshal(bs)
	if err != nil {
		return nil, err
	}
	data = append(data, '\n')

	lockPath := filepath.Join(stateDir, "supervisor.lock")
	lf, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	defer lf.Close()
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		return nil, err
	}
	defer func() { _ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN) }()

	tmp, err := os.CreateTemp(stateDir, ".boot.json.*")
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	if _, wErr := tmp.Write(data); wErr != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return nil, wErr
	}
	if cErr := tmp.Close(); cErr != nil {
		_ = os.Remove(tmpPath)
		return nil, cErr
	}
	if err := os.Chmod(tmpPath, 0o600); err != nil {
		_ = os.Remove(tmpPath)
		return nil, err
	}
	if err := os.Rename(tmpPath, filepath.Join(stateDir, "boot.json")); err != nil {
		_ = os.Remove(tmpPath)
		return nil, err
	}
	return data, nil
}
