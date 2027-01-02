package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
)

const maxRuntimeReadBytes = 4096

func defaultRuntimeFallbackDir() string {
	return filepath.Join(os.TempDir(), fmt.Sprintf("kgrun-%d", os.Getuid()))
}

func defaultRuntimeFile(name string) string {
	if dir := os.Getenv("XDG_RUNTIME_DIR"); dir != "" {
		return filepath.Join(dir, name)
	}
	return filepath.Join(defaultRuntimeFallbackDir(), name)
}

func isInDefaultFallbackDir(path string) bool {
	return filepath.Clean(filepath.Dir(path)) == filepath.Clean(defaultRuntimeFallbackDir())
}

// verifySafeRuntimeDir checks via Lstat that dir exists, is not a symlink,
// is a directory, is owned by the current UID, and has no group/world perms.
func verifySafeRuntimeDir(dir string) error {
	fi, err := os.Lstat(dir)
	if err != nil {
		return err
	}
	if fi.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("refusing symlink runtime dir: %s", dir)
	}
	if !fi.IsDir() {
		return fmt.Errorf("refusing non-directory runtime dir: %s", dir)
	}
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		return fmt.Errorf("cannot verify ownership of runtime dir: %s", dir)
	}
	if st.Uid != uint32(os.Getuid()) {
		return fmt.Errorf("refusing runtime dir owned by uid %d (expected %d): %s", st.Uid, os.Getuid(), dir)
	}
	if fi.Mode().Perm()&0o077 != 0 {
		return fmt.Errorf("refusing runtime dir with overly permissive mode %04o: %s", fi.Mode().Perm(), dir)
	}
	return nil
}

// ensureSafeRuntimeDir creates dir with mode 0700 if missing and verifies its
// type, ownership, and permissions via Lstat.
func ensureSafeRuntimeDir(dir string) error {
	_, err := os.Lstat(dir)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		if mkErr := os.MkdirAll(dir, 0o700); mkErr != nil && !errors.Is(mkErr, os.ErrExist) {
			return mkErr
		}
	}
	return verifySafeRuntimeDir(dir)
}

// openNoFollow creates/opens a regular file owned by the current UID without
// following symlinks (O_NOFOLLOW).
func openNoFollow(path string, flags int, perm os.FileMode) (*os.File, error) {
	if isInDefaultFallbackDir(path) {
		var err error
		if flags&os.O_CREATE != 0 {
			err = ensureSafeRuntimeDir(filepath.Dir(path))
		} else {
			err = verifySafeRuntimeDir(filepath.Dir(path))
		}
		if err != nil {
			return nil, err
		}
	}
	if fi, err := os.Lstat(path); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return nil, fmt.Errorf("refusing non-regular or symlink: %s", path)
	} else if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	f, err := os.OpenFile(path, flags|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, perm)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			return nil, fmt.Errorf("refusing symlink: %s: %w", path, err)
		}
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		_ = f.Close()
		return nil, fmt.Errorf("refusing non-regular file: %s", path)
	}
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		_ = f.Close()
		return nil, fmt.Errorf("cannot verify ownership of %s", path)
	}
	if st.Uid != uint32(os.Getuid()) {
		_ = f.Close()
		return nil, fmt.Errorf("refusing file owned by uid %d (expected %d): %s", st.Uid, os.Getuid(), path)
	}
	return f, nil
}

func writeFileNoFollow(path string, data []byte, perm os.FileMode) error {
	f, err := openNoFollow(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		return err
	}
	return f.Chmod(perm)
}

// readFileNoFollowOwned opens path with O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK,
// verifies via f.Stat() that the open descriptor is a regular file owned by
// the current UID, and reads at most maxBytes bytes.
func readFileNoFollowOwned(path string, maxBytes int64) ([]byte, error) {
	if isInDefaultFallbackDir(path) {
		if err := verifySafeRuntimeDir(filepath.Dir(path)); err != nil {
			return nil, err
		}
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK, 0)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			return nil, fmt.Errorf("refusing symlink: %s: %w", path, err)
		}
		return nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("refusing non-regular file: %s", path)
	}
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		return nil, fmt.Errorf("cannot verify ownership of %s", path)
	}
	if st.Uid != uint32(os.Getuid()) {
		return nil, fmt.Errorf("refusing file owned by uid %d (expected %d): %s", st.Uid, os.Getuid(), path)
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("refusing oversized runtime file: %s", path)
	}
	return data, nil
}
