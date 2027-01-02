package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type preparedPiTarget struct {
	path   string
	exists bool
	raw    []byte
	out    []byte
	perm   os.FileMode
	status string // "would-create", "would-update", or "up-to-date"
}

func marshalProviderAny(provider *PiProviderConfig) (any, error) {
	providerJSON, err := json.Marshal(provider)
	if err != nil {
		return nil, err
	}
	var providerAny any
	if err := json.Unmarshal(providerJSON, &providerAny); err != nil {
		return nil, fmt.Errorf("failed to read generated provider schema: %w", err)
	}
	return providerAny, nil
}

// preparePiProviderFile validates path, inspects any existing models.json,
// compares the merged provider, and renders the merged bytes without touching
// the filesystem.
func preparePiProviderFile(path, providerID string, providerAny any) (*preparedPiTarget, error) {
	info, statErr := os.Lstat(path)
	exists := statErr == nil
	if statErr != nil && !os.IsNotExist(statErr) {
		return nil, fmt.Errorf("failed to stat %s: %w", path, statErr)
	}
	var raw []byte
	var doc map[string]any
	perm := os.FileMode(0o600)
	if exists {
		if info.Mode()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("refusing symlink target: %s", path)
		}
		if !info.Mode().IsRegular() {
			return nil, fmt.Errorf("target path is not a regular file: %s", path)
		}
		f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
		if err != nil {
			return nil, fmt.Errorf("failed to open %s: %w", path, err)
		}
		fInfo, statErr := f.Stat()
		if statErr != nil {
			_ = f.Close()
			return nil, fmt.Errorf("failed to stat %s: %w", path, statErr)
		}
		if !fInfo.Mode().IsRegular() {
			_ = f.Close()
			return nil, fmt.Errorf("target path is not a regular file: %s", path)
		}
		perm = fInfo.Mode().Perm()
		raw, err = io.ReadAll(f)
		closeErr := f.Close()
		if err != nil {
			return nil, fmt.Errorf("failed to read %s: %w", path, err)
		}
		if closeErr != nil {
			return nil, fmt.Errorf("failed to close %s: %w", path, closeErr)
		}
		var rootAny any
		if err := json.Unmarshal(raw, &rootAny); err != nil {
			return nil, fmt.Errorf("existing models.json %s is not valid JSON: %w", path, err)
		}
		doc, _ = rootAny.(map[string]any)
		if doc == nil {
			return nil, fmt.Errorf("existing models.json %s root must be a JSON object", path)
		}
		if rawProviders, ok := doc["providers"]; ok && rawProviders != nil {
			if _, ok := rawProviders.(map[string]any); !ok {
				return nil, fmt.Errorf("existing models.json %s providers field must be a JSON object", path)
			}
		}
		if providers, _ := doc["providers"].(map[string]any); providers != nil {
			if cur, ok := providers[providerID]; ok && reflect.DeepEqual(cur, providerAny) {
				return &preparedPiTarget{
					path:   path,
					exists: true,
					perm:   perm,
					status: "up-to-date",
				}, nil
			}
		}
	} else {
		doc = map[string]any{}
	}

	providers, _ := doc["providers"].(map[string]any)
	if providers == nil {
		providers = map[string]any{}
	}
	providers[providerID] = providerAny
	doc["providers"] = providers

	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("failed to marshal merged models.json for %s: %w", path, err)
	}
	out = append(out, '\n')

	status := "would-create"
	if exists {
		status = "would-update"
	}
	return &preparedPiTarget{
		path:   path,
		exists: exists,
		raw:    raw,
		out:    out,
		perm:   perm,
		status: status,
	}, nil
}

// commitPiProviderFile writes a previously prepared target atomically,
// creating a collision-free backup and pruning older backups on updates.
func commitPiProviderFile(prep *preparedPiTarget, now time.Time, maxBackups int) (string, []string, error) {
	if prep.status == "up-to-date" {
		return "up-to-date", nil, nil
	}
	dir := filepath.Dir(prep.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", nil, err
	}
	tmp, err := os.CreateTemp(dir, ".models.json.tmp.*")
	if err != nil {
		return "", nil, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(prep.perm); err != nil {
		tmp.Close()
		return "", nil, err
	}
	if _, err := tmp.Write(prep.out); err != nil {
		tmp.Close()
		return "", nil, err
	}
	if err := tmp.Close(); err != nil {
		return "", nil, err
	}
	var backupPath string
	if prep.exists {
		baseBackup := prep.path + ".bak." + now.UTC().Format("20060102T150405Z")
		backupPath, err = writeBackupExclusiveNoFollow(baseBackup, prep.raw, prep.perm)
		if err != nil {
			return "", nil, err
		}
	}
	if err := os.Rename(tmpName, prep.path); err != nil {
		return "", nil, err
	}
	if prep.exists {
		var warnings []string
		if err := prunePiBackups(prep.path, backupPath, maxBackups); err != nil {
			warnings = append(warnings, fmt.Sprintf("failed to prune old backups for %s: %v", prep.path, err))
		}
		return "updated", warnings, nil
	}
	return "created", nil, nil
}

// MergePiProviderFile merges provider under providers[providerID] in the
// models.json at path, preserving every other key/provider. It returns
// "created", "updated", or "up-to-date" (deep-equal provider already
// present: no write, no backup). Updates write a .bak.<UTC> backup (with a
// numeric suffix on same-second collision) and preserve the existing file
// mode; fresh files are created with 0600.
func MergePiProviderFile(path, providerID string, provider *PiProviderConfig, now time.Time) (string, error) {
	providerAny, err := marshalProviderAny(provider)
	if err != nil {
		return "", err
	}
	prep, err := preparePiProviderFile(path, providerID, providerAny)
	if err != nil {
		return "", err
	}
	status, _, err := commitPiProviderFile(prep, now, DefaultMaxPiBackups)
	return status, err
}

func nextSameSecondBackupSeq(basePath string) (int, error) {
	if info, err := os.Lstat(basePath); err == nil && info.Mode()&os.ModeSymlink != 0 {
		return 0, fmt.Errorf("refusing symlink backup path: %s", basePath)
	}
	maxSeq := -1
	if info, err := os.Lstat(basePath); err == nil && info.Mode().IsRegular() {
		maxSeq = 0
	}
	matches, _ := filepath.Glob(basePath + ".*")
	prefix := basePath + "."
	for _, m := range matches {
		if !strings.HasPrefix(m, prefix) {
			continue
		}
		n, err := strconv.Atoi(strings.TrimPrefix(m, prefix))
		if err != nil || n <= 0 {
			continue
		}
		if n > maxSeq {
			maxSeq = n
		}
	}
	return maxSeq + 1, nil
}

func writeBackupExclusiveNoFollow(basePath string, data []byte, perm os.FileMode) (string, error) {
	startSeq, err := nextSameSecondBackupSeq(basePath)
	if err != nil {
		return "", err
	}
	const maxCollisionAttempts = 1000
	for i := 0; i < maxCollisionAttempts; i++ {
		seq := startSeq + i
		candidate := basePath
		if seq > 0 {
			candidate = fmt.Sprintf("%s.%d", basePath, seq)
		}
		err := writeExclusiveNoFollow(candidate, data, perm)
		if err == nil {
			return candidate, nil
		}
		if errors.Is(err, os.ErrExist) {
			if info, statErr := os.Lstat(candidate); statErr == nil && info.Mode()&os.ModeSymlink != 0 {
				return "", fmt.Errorf("refusing symlink backup path: %s", candidate)
			}
			continue
		}
		return "", err
	}
	return "", fmt.Errorf("failed to create unique backup for %s after %d attempts", basePath, maxCollisionAttempts)
}

func writeExclusiveNoFollow(path string, data []byte, perm os.FileMode) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, perm)
	if err != nil {
		return fmt.Errorf("failed to create backup %s: %w", path, err)
	}
	if err := f.Chmod(perm); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(path)
		return err
	}
	return nil
}

type backupEntry struct {
	path string
	ts   string
	seq  int
}

func parsePiBackupSuffix(suffix string) (string, int, bool) {
	ts := suffix
	seq := 0
	if dot := strings.IndexByte(suffix, '.'); dot >= 0 {
		ts = suffix[:dot]
		n, err := strconv.Atoi(suffix[dot+1:])
		if err != nil || n <= 0 {
			return "", 0, false
		}
		seq = n
	}
	if _, err := time.Parse("20060102T150405Z", ts); err != nil {
		return "", 0, false
	}
	return ts, seq, true
}

func prunePiBackups(targetPath, keepPath string, keep int) error {
	if keep <= 0 {
		return nil
	}
	prefix := targetPath + ".bak."
	matches, err := filepath.Glob(prefix + "*")
	if err != nil {
		return err
	}
	entries := make([]backupEntry, 0, len(matches))
	for _, m := range matches {
		if !strings.HasPrefix(m, prefix) {
			continue
		}
		ts, seq, ok := parsePiBackupSuffix(strings.TrimPrefix(m, prefix))
		if !ok {
			continue
		}
		info, err := os.Lstat(m)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		entries = append(entries, backupEntry{path: m, ts: ts, seq: seq})
	}
	if len(entries) <= keep {
		return nil
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].ts != entries[j].ts {
			return entries[i].ts < entries[j].ts
		}
		if entries[i].seq != entries[j].seq {
			return entries[i].seq < entries[j].seq
		}
		return entries[i].path < entries[j].path
	})
	toRemove := len(entries) - keep
	var removeErrs []error
	for _, e := range entries {
		if toRemove <= 0 {
			break
		}
		if e.path == keepPath {
			continue
		}
		if err := os.Remove(e.path); err != nil && !errors.Is(err, os.ErrNotExist) {
			removeErrs = append(removeErrs, err)
			continue
		}
		toRemove--
	}
	return errors.Join(removeErrs...)
}
