package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Model inventory: Hugging Face hub cache + common local folders + Settings
// extra dirs. Targets (loadable weights) are listed; mmproj/mtp sidecars
// attach to the targets they serve. Classification mirrors the bubo
// inventory: fn first, then 27b, a3b, vl4b, other.

type Model struct {
	Name   string `json:"name"`
	Repo   string `json:"repo,omitempty"`
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	Quant  string `json:"quant,omitempty"`
	Ctx    int64  `json:"ctx,omitempty"`
	Family string `json:"family"`
	Shards int    `json:"shards,omitempty"`
	Mtp    string `json:"mtp,omitempty"`
	Vision string `json:"vision,omitempty"`
	Served string `json:"served,omitempty"`
}

type scanResult struct {
	Models []Model  `json:"models"`
	Roots  []string `json:"roots"`
	Ms     int64    `json:"ms"`
}

var (
	scanMu    sync.Mutex
	scanCache *scanResult
	scanAt    time.Time
)

func hubDir() string {
	if h := os.Getenv("HF_HUB_CACHE"); h != "" {
		return h
	}
	if h := os.Getenv("HF_HOME"); h != "" {
		return filepath.Join(h, "hub")
	}
	return filepath.Join(os.Getenv("USERPROFILE"), ".cache", "huggingface", "hub")
}

func modelRoots() []string {
	roots := []string{hubDir(),
		filepath.Join(os.Getenv("USERPROFILE"), "models"),
		filepath.Join(os.Getenv("USERPROFILE"), ".lmstudio", "models"),
		filepath.Join(os.Getenv("USERPROFILE"), ".cache", "lm-studio", "models"),
	}
	for _, d := range sett.ExtraDirs {
		if d != "" {
			roots = append(roots, d)
		}
	}
	return roots
}

type rec struct {
	path, repo, file string
}

var reSplit = regexp.MustCompile(`(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

var reQuant = regexp.MustCompile(`(?i)(BF16|F16|F32|(?:UD-)?I?Q[0-9]+(?:[_-][A-Z0-9]{1,2})*)`)

func scanModels(force bool) *scanResult {
	scanMu.Lock()
	defer scanMu.Unlock()
	if scanCache != nil && !force && time.Since(scanAt) < 60*time.Second {
		return scanCache
	}
	t0 := time.Now()
	var recs []rec
	hub := hubDir()
	if fileExists(hub) {
		recs = append(recs, scanHub(hub)...)
	}
	for _, root := range modelRoots() {
		if !fileExists(root) || root == hub {
			continue
		}
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if p != root && strings.HasPrefix(d.Name(), ".") {
					return fs.SkipDir
				}
				return nil
			}
			if strings.HasSuffix(strings.ToLower(d.Name()), ".gguf") {
				recs = append(recs, rec{path: p, file: d.Name()})
			}
			return nil
		})
	}
	result := buildTargets(recs)
	sort.SliceStable(result, func(i, j int) bool {
		fi, fj := famOrder(result[i].Family), famOrder(result[j].Family)
		if fi != fj {
			return fi < fj
		}
		if result[i].Name != result[j].Name {
			return result[i].Name < result[j].Name
		}
		return result[i].Size > result[j].Size
	})
	var roots []string
	for _, r := range modelRoots() {
		if fileExists(r) {
			roots = append(roots, r)
		}
	}
	res := &scanResult{Models: result, Roots: roots, Ms: time.Since(t0).Milliseconds()}
	scanCache, scanAt = res, time.Now()
	return res
}

// scanHub lists one rec per hub blob, newest snapshot winning.
func scanHub(hub string) []rec {
	es, _ := os.ReadDir(hub)
	var recs []rec
	for _, e := range es {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), "models--") {
			continue
		}
		repo := strings.ReplaceAll(strings.TrimPrefix(e.Name(), "models--"), "--", "/")
		snaps, _ := os.ReadDir(filepath.Join(hub, e.Name(), "snapshots"))
		// oldest first so the newest revision overwrites per relative path
		sort.Slice(snaps, func(i, j int) bool {
			di, _ := snaps[i].Info()
			dj, _ := snaps[j].Info()
			if di == nil || dj == nil {
				return snaps[i].Name() < snaps[j].Name()
			}
			return di.ModTime().Before(dj.ModTime())
		})
		byRel := map[string]string{}
		for _, s := range snaps {
			sd := filepath.Join(hub, e.Name(), "snapshots", s.Name())
			_ = filepath.WalkDir(sd, func(p string, d fs.DirEntry, err error) error {
				if err != nil || d.IsDir() {
					return nil
				}
				if !strings.HasSuffix(strings.ToLower(d.Name()), ".gguf") {
					return nil
				}
				rel, _ := filepath.Rel(sd, p)
				byRel[rel] = p
				return nil
			})
		}
		for _, p := range byRel {
			recs = append(recs, rec{path: p, repo: repo, file: filepath.Base(p)})
		}
	}
	return recs
}

// buildTargets groups split shards into one entry, parses headers and
// attaches mmproj/mtp sidecars to same-repo or same-dir targets.
func buildTargets(recs []rec) []Model {
	type grp struct {
		size   int64
		best   rec
		bestN  int
		total  int
		found  int
	}
	groups := map[string]*grp{}
	var order []string
	for _, r := range recs {
		m := reSplit.FindStringSubmatch(r.file)
		key := r.path
		n, tot := 1, 1
		if m != nil {
			key = filepath.Dir(r.path) + "/" + m[1]
			n, _ = strconv.Atoi(m[2])
			tot, _ = strconv.Atoi(m[3])
		}
		g := groups[key]
		if g == nil {
			g = &grp{bestN: 1 << 30}
			groups[key] = g
			order = append(order, key)
		}
		g.total = tot
		if st, err := os.Stat(r.path); err == nil {
			g.size += st.Size()
			g.found++
		}
		if n < g.bestN {
			g.best, g.bestN = r, n
		}
	}
	var out []Model
	for _, key := range order {
		g := groups[key]
		if g.best.path == "" {
			continue
		}
		mt, ctx := ggufHeader(g.best.path)
		lower := strings.ToLower(g.best.file)
		nm := strings.TrimSuffix(g.best.file, ".gguf")
		if mm := reSplit.FindStringSubmatch(g.best.file); mm != nil {
			nm = mm[1]
		}
		m := Model{
			Name:   nm,
			Repo:   g.best.repo,
			Path:   g.best.path,
			Size:   g.size,
			Quant:  strings.ToUpper(reQuant.FindString(strings.ToLower(nm))),
			Ctx:    ctx,
			Family: familyOf(mt, lower),
		}
		if g.total > 1 {
			m.Shards = g.total
		}
		if m.Repo != "" && m.Quant != "" {
			m.Served = m.Repo + ":" + m.Quant
		}
		out = append(out, m)
	}
	// split targets vs sidecars
	var targets, sidecars []Model
	for _, m := range out {
		base := strings.ToLower(filepath.Base(m.Path))
		switch {
		case strings.Contains(base, "mmproj"),
			strings.Contains(base, "mtp-"),
			strings.Contains(base, "dspark"),
			strings.Contains(base, "dflash"):
			sidecars = append(sidecars, m)
		default:
			targets = append(targets, m)
		}
	}
	for _, s := range sidecars {
		base := strings.ToLower(filepath.Base(s.Path))
		for i := range targets {
			t := &targets[i]
			match := s.Repo != "" && t.Repo == s.Repo
			if s.Repo == "" {
				match = filepath.Dir(t.Path) == filepath.Dir(s.Path)
			}
			if !match {
				continue
			}
			switch {
			case strings.Contains(base, "mmproj") && t.Vision == "":
				t.Vision = s.Path
			case strings.Contains(base, "mtp-") || strings.Contains(base, "dspark"):
				// engine hc-mixers accept only Q8_0/BF16/F16 drafts; prefer shared-Q8_0
				if t.Mtp == "" || mtpRank(base) < mtpRank(strings.ToLower(filepath.Base(t.Mtp))) {
					t.Mtp = s.Path
				}
			}
		}
	}
	return targets
}

// mtpRank orders MTP drafts by engine-loadable quant: hc-mixer weights
// accept Q8_0/BF16/F16, so Q4_K drafts (e.g. *-Q4_K_M) fail to load.
func mtpRank(lowerBase string) int {
	switch {
	case strings.Contains(lowerBase, "shared-q8_0"):
		return 0
	case strings.Contains(lowerBase, "q8_0"):
		return 1
	default:
		return 2
	}
}

func famOrder(f string) int {
	switch f {
	case "fn":
		return 0
	case "27b":
		return 1
	case "a3b":
		return 2
	case "vl4b":
		return 3
	}
	return 4
}

func familyOf(mt, lower string) string {
	switch {
	case strings.HasPrefix(mt, "qwen3_5_flash_large"),
		strings.Contains(lower, "flash-next"):
		return "fn"
	case strings.HasPrefix(mt, "qwen3_5_flash_small"),
		strings.Contains(lower, "a3b"):
		return "a3b"
	case mt == "qwen3_6_dense", strings.Contains(lower, "27b"):
		return "27b"
	case mt == "qwen3_5_vl", strings.Contains(lower, "qwen3.5-4b"):
		return "vl4b"
	}
	return "other"
}

// ---------- GGUF header ----------

// ggufHeader reads universal.model_type and general.context_length, stopping
// before the tokenizer blobs (same early-out as the PowerShell inventory).
func ggufHeader(path string) (modelType string, ctx int64) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<15)
	magic := make([]byte, 4)
	if _, err := io.ReadFull(br, magic); err != nil || string(magic) != "GGUF" {
		return "", 0
	}
	var ver uint32
	var nT, nKV uint64
	if err := binary.Read(br, binary.LittleEndian, &ver); err != nil {
		return "", 0
	}
	if err := binary.Read(br, binary.LittleEndian, &nT); err != nil {
		return "", 0
	}
	if err := binary.Read(br, binary.LittleEndian, &nKV); err != nil {
		return "", 0
	}
	if nKV > 5000 {
		nKV = 5000
	}
	for i := uint64(0); i < nKV; i++ {
		key, err := ggStr(br)
		if err != nil {
			return
		}
		var t uint32
		if err := binary.Read(br, binary.LittleEndian, &t); err != nil {
			return
		}
		switch {
		case key == "universal.model_type" && t == 8:
			modelType, _ = ggStr(br)
			continue
		case strings.HasSuffix(key, ".context_length") && (t == 4 || t == 10):
			// Most GGUFs use general.context_length; others use the
			// architecture prefix (qwen4exp.context_length, llama.context_length).
			if t == 4 {
				var v uint32
				if err := binary.Read(br, binary.LittleEndian, &v); err != nil {
					return
				}
				ctx = int64(v)
			} else {
				var v uint64
				if err := binary.Read(br, binary.LittleEndian, &v); err != nil {
					return
				}
				ctx = int64(v)
			}
			continue
		case strings.HasPrefix(key, "tokenizer"):
			return
		}
		if err := ggSkip(br, t); err != nil {
			return
		}
	}
	return
}

func ggStr(br *bufio.Reader) (string, error) {
	var n uint64
	if err := binary.Read(br, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", errors.New("gguf: string too long")
	}
	b := make([]byte, n)
	_, err := io.ReadFull(br, b)
	return string(b), err
}

var ggSizes = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

func ggSkip(br *bufio.Reader, t uint32) error {
	if t == 8 {
		_, err := ggStr(br)
		return err
	}
	if t == 9 {
		var et uint32
		var n uint64
		if err := binary.Read(br, binary.LittleEndian, &et); err != nil {
			return err
		}
		if err := binary.Read(br, binary.LittleEndian, &n); err != nil {
			return err
		}
		if et == 8 {
			for ; n > 0; n-- {
				if _, err := ggStr(br); err != nil {
					return err
				}
			}
			return nil
		}
		sz := ggSizes[et]
		if sz == 0 || n > 1<<24 {
			return errors.New("gguf: bad array")
		}
		_, err := br.Discard(int(n) * sz)
		return err
	}
	if sz := ggSizes[t]; sz > 0 {
		_, err := br.Discard(sz)
		return err
	}
	return errors.New("gguf: bad type")
}
