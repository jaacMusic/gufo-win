package main

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

// ---------- windows process helpers ----------

var (
	pCreateJob      = k32.NewProc("CreateJobObjectW")
	pSetJobInfo     = k32.NewProc("SetInformationJobObject")
	pAssignProcJob  = k32.NewProc("AssignProcessToJobObject")
	pOpenProcessJob = k32.NewProc("OpenProcess")
	pCreateMutexW   = k32.NewProc("CreateMutexW")
	pFindWindowW    = u32.NewProc("FindWindowW")
	pSetForegroundW = u32.NewProc("SetForegroundWindow")
	pGetLastError   = k32.NewProc("GetLastError")
)

// Resolve eagerly so no lazy GetProcAddress lands between CreateMutexW and
// GetLastError, which would clobber the ERROR_ALREADY_EXISTS we must read.
func init() {
	pCreateMutexW.Find()
	pFindWindowW.Find()
	pSetForegroundW.Find()
	pGetLastError.Find()
}

// jobExtLimitInfo mirrors JOBOBJECT_EXTENDED_LIMIT_INFORMATION; must stay 136
// bytes on x64 or SetInformationJobObject rejects it.
type jobExtLimitInfo struct {
	perProcTime, perJobTime, limitFlags uint32
	minWS, maxWS                        uintptr
	activeProc                          uint32
	affinity                            uint64
	prioClass, schedClass               uint32
	io                                  [6]uint64
	procMemLim, jobMemLim               uintptr
	procMemPeak, jobMemPeak             uintptr
}

// jobKillOnClose puts pid in a job that kills it when this app dies, so a
// crashed gufo-desk never leaves gufo.exe holding the GPU (Strata does the
// same). The job handle is kept open for the app's lifetime; returns 0 on
// failure, in which case there is simply no crash protection.
func jobKillOnClose(pid int) uintptr {
	j, _, _ := pCreateJob.Call(0, 0)
	if j == 0 {
		return 0
	}
	var li jobExtLimitInfo
	li.limitFlags = 0x2000 // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if unsafe.Sizeof(li) != 136 {
		procCloseHandle.Call(j)
		return 0
	}
	if r, _, _ := pSetJobInfo.Call(j, 9, uintptr(unsafe.Pointer(&li)), uintptr(unsafe.Sizeof(li))); r == 0 {
		procCloseHandle.Call(j)
		return 0
	}
	if h, _, _ := pOpenProcessJob.Call(0x1F0FFF, 0, uintptr(pid)); h != 0 { // PROCESS_ALL_ACCESS
		pAssignProcJob.Call(j, h)
		procCloseHandle.Call(h)
	}
	return j
}

// singleInstance returns false and focuses the running app when another copy
// of gufo-desk is already up, so two engines never fight over the GPU.
func singleInstance() bool {
	h, _, _ := pCreateMutexW.Call(0, 0, uintptr(unsafe.Pointer(ptr("GufoDesk.SingleInstance"))))
	if h == 0 {
		return true
	}
	if e, _, _ := pGetLastError.Call(); e == 183 { // ERROR_ALREADY_EXISTS
		if wf, _, _ := pFindWindowW.Call(uintptr(unsafe.Pointer(ptr("gufoDeskMain"))), 0); wf != 0 {
			pShowWin.Call(wf, 9) // SW_RESTORE
			pSetForegroundW.Call(wf)
		} else {
			alert("Gufo Desk is already running.")
		}
		return false
	}
	return true
}

// ---------- settings ----------

type Settings struct {
	EnginePath string                       `json:"enginePath"`
	RockPath   string                       `json:"rockPath"`
	ExtraDirs  []string                     `json:"extraDirs"`
	LastForm   map[string]string            `json:"lastForm"`
	Templates  map[string]map[string]string `json:"templates"`
	ModelCtx   map[string]string            `json:"modelCtx,omitempty"` // model path -> context override
}

var (
	setMu   sync.Mutex
	sett    Settings
	setPath string
)

func loadSettings() {
	dir := filepath.Join(os.Getenv("LOCALAPPDATA"), "gufo-desk")
	setPath = filepath.Join(dir, "settings.json")
	sett = Settings{LastForm: map[string]string{}}
	if b, err := os.ReadFile(setPath); err == nil {
		_ = json.Unmarshal(b, &sett)
	}
	if sett.LastForm == nil {
		sett.LastForm = map[string]string{}
	}
	if sett.ModelCtx == nil {
		sett.ModelCtx = map[string]string{}
	}
}

// ctxOverride returns the saved context for a model path ("" = no override).
func ctxOverride(path string) string {
	setMu.Lock()
	defer setMu.Unlock()
	return sett.ModelCtx[path]
}

// setCtxOverride stores a per-model context; "" removes the override.
func setCtxOverride(path, val string) {
	setMu.Lock()
	if sett.ModelCtx == nil {
		sett.ModelCtx = map[string]string{}
	}
	if val == "" {
		delete(sett.ModelCtx, path)
	} else {
		sett.ModelCtx[path] = val
	}
	setMu.Unlock()
}

func saveSettings() {
	setMu.Lock()
	b, err := json.MarshalIndent(sett, "", "  ")
	setMu.Unlock()
	if err == nil {
		_ = os.MkdirAll(filepath.Dir(setPath), 0o755)
		_ = os.WriteFile(setPath, b, 0o644)
	}
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }

// ---------- engine ----------

type Engine struct {
	mu      sync.Mutex
	cmd     *exec.Cmd
	pid     int
	port    int
	started time.Time
	exit    string
	job     uintptr  // kill-on-close job handle, open for the app lifetime
	lines   []string // ring, cap 800, each prefixed with seq + tab
	logSeq  int64
}

var eng Engine

const logCap = 800

func (e *Engine) running() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cmd != nil && e.cmd.ProcessState == nil
}

func engPid() int {
	eng.mu.Lock()
	defer eng.mu.Unlock()
	if eng.cmd != nil && eng.cmd.ProcessState == nil {
		return eng.pid
	}
	return 0
}

func (e *Engine) start(args []string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cmd != nil && e.cmd.ProcessState == nil {
		return fmt.Errorf("engine already running (pid %d)", e.pid)
	}
	exe := sett.EnginePath
	if exe == "" {
		if exe, _ = exec.LookPath("gufo.exe"); exe == "" { // empty setting: whatever PATH resolves
			exe = "gufo.exe"
		}
	}
	if !fileExists(exe) {
		return fmt.Errorf("engine not found: %s (fix it in Settings)", exe)
	}
	bin := filepath.Dir(exe)
	cmd := exec.Command(exe, args...)
	// TheRock runtime DLLs (rocblas, amdhip, ...) must be on PATH or gufo
	// dies with 0xC0000135 before printing anything.
	cmd.Env = append(os.Environ(), "PATH="+bin+";"+sett.RockPath+";"+os.Getenv("PATH"))
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	e.cmd = cmd
	e.pid = cmd.Process.Pid
	e.port = formPort(args)
	e.started = time.Now()
	e.exit = ""
	e.lines = nil
	if e.job != 0 {
		procCloseHandle.Call(e.job) // previous engine is dead; release its job
		e.job = 0
	}
	e.job = jobKillOnClose(e.pid)
	done := make(chan struct{})
	go func() { e.pump(out); close(done) }()
	go func() {
		<-done // drain all output before Wait closes the pipe, or the crash
		// log tail is lost
		err := cmd.Wait()
		e.mu.Lock()
		if err != nil {
			e.exit = err.Error()
		} else {
			e.exit = "exited cleanly"
		}
		e.mu.Unlock()
	}()
	return nil
}

func formPort(args []string) int {
	for i, a := range args {
		if a == "--port" && i+1 < len(args) {
			var p int
			fmt.Sscanf(args[i+1], "%d", &p)
			return p
		}
	}
	return 8888
}

func (e *Engine) stop() error {
	e.mu.Lock()
	pid := e.pid
	run := e.cmd != nil && e.cmd.ProcessState == nil
	e.mu.Unlock()
	if run {
		return taskkill(pid)
	}
	// An engine started outside the app still owns the GPU and the port;
	// without this the user can edit settings but never apply them.
	pids := gufoPids()
	if len(pids) == 0 {
		return fmt.Errorf("engine is not running")
	}
	for _, p := range pids {
		if err := taskkill(p); err != nil {
			return err
		}
	}
	return nil
}

func taskkill(pid int) error {
	c := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(pid))
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return c.Run()
}

func (e *Engine) pump(r interface{ Read([]byte) (int, error) }) {
	buf := make([]byte, 8192)
	var carry []byte
	for {
		n, err := r.Read(buf)
		if n > 0 {
			data := append(carry, buf[:n]...)
			parts := strings.Split(string(data), "\n")
			carry = []byte(parts[len(parts)-1])
			e.mu.Lock()
			for _, l := range parts[:len(parts)-1] {
				l = strings.TrimRight(l, "\r")
				if l == "" {
					continue
				}
				e.logSeq++
				e.lines = append(e.lines, fmt.Sprintf("%d\t%s", e.logSeq, l))
				if len(e.lines) > logCap {
					e.lines = e.lines[len(e.lines)-logCap:]
				}
			}
			e.mu.Unlock()
		}
		if err != nil {
			return
		}
	}
}

func (e *Engine) logSince(seq int64) ([]string, int64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]string, 0, 64)
	last := seq
	for _, l := range e.lines {
		i := strings.IndexByte(l, '\t')
		if i <= 0 {
			continue
		}
		var n int64
		fmt.Sscanf(l[:i], "%d", &n)
		if n > last {
			out = append(out, l[i+1:])
			last = n
		}
	}
	return out, last
}

// ---------- engine health (cached 1 s) ----------

var hc struct {
	sync.Mutex
	t     time.Time
	up    bool
	model string
	latMs int64
}

func health(port int) (bool, string, int64) {
	hc.Lock()
	defer hc.Unlock()
	if !hc.t.IsZero() && time.Since(hc.t) < time.Second {
		return hc.up, hc.model, hc.latMs
	}
	hc.t = time.Now()
	hc.up, hc.model, hc.latMs = probeHealth(port)
	return hc.up, hc.model, hc.latMs
}

func probeHealth(port int) (bool, string, int64) {
	t0 := time.Now()
	c := &http.Client{Timeout: 900 * time.Millisecond}
	r, err := c.Get(fmt.Sprintf("http://127.0.0.1:%d/health", port))
	lat := time.Since(t0).Milliseconds()
	if err != nil {
		return false, "", lat
	}
	r.Body.Close()
	if r.StatusCode != 200 {
		return false, "", lat
	}
	model := ""
	if r, err := c.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/models", port)); err == nil {
		var v struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		json.NewDecoder(r.Body).Decode(&v)
		r.Body.Close()
		if len(v.Data) > 0 {
			model = v.Data[0].ID
		}
	}
	return true, model, lat
}

// gufoPids lists live gufo.exe processes: one engine at a time, the weights
// do not fit twice in unified memory.
func gufoPids() []int { return procPids("gufo.exe") }

// procPids lists live processes of the given image name.
func procPids(image string) []int {
	out, err := exec.Command("tasklist", "/fi", "imagename eq "+image, "/fo", "list").Output()
	if err != nil {
		return nil
	}
	var pids []int
	hit := false
	for _, l := range strings.Split(string(out), "\n") {
		l = strings.TrimSpace(l)
		switch {
		case strings.HasPrefix(l, "Image Name:"):
			hit = strings.Contains(l, image)
		case hit && strings.HasPrefix(l, "PID:"):
			var p int
			fmt.Sscanf(strings.TrimSpace(strings.TrimPrefix(l, "PID:")), "%d", &p)
			if p > 0 {
				pids = append(pids, p)
			}
			hit = false
		}
	}
	return pids
}

// ---------- command builder ----------

// buildArgs turns the launch form into `serve ... llm ...`. Empty values pass
// nothing, so engine defaults win. Fields with OnFlag are on/off pairs:
// on -> Flag, off -> the --no- form, auto/empty -> nothing.
func buildArgs(req map[string]string) []string {
	var serveA, llmA []string
	add := func(f Field, a ...string) {
		if f.Phase == "llm" {
			llmA = append(llmA, a...)
		} else {
			serveA = append(serveA, a...)
		}
	}
	for _, f := range flagFields {
		v := strings.TrimSpace(req[f.ID])
		switch {
		case f.ID == "extra":
		case f.Type == "bool":
			if v == "1" || v == "true" {
				add(f, f.Flag)
			}
		case f.OnFlag != "":
			switch v {
			case "on":
				if f.Flag != "" {
					add(f, f.Flag)
				}
			case "off":
				add(f, f.OnFlag)
			}
		case v != "":
			add(f, f.Flag, v)
		}
	}
	args := append([]string{"serve"}, serveA...)
	args = append(args, "llm")
	args = append(args, llmA...)
	return append(args, tokenize(req["extra"])...)
}

// tokenize splits a raw flag string, honoring double quotes.
func tokenize(s string) []string {
	var out []string
	var cur []rune
	inQ := false
	for _, r := range s {
		switch {
		case r == 34:
			inQ = !inQ
		case r == 32 && !inQ:
			if len(cur) > 0 {
				out = append(out, string(cur))
				cur = cur[:0]
			}
		default:
			cur = append(cur, r)
		}
	}
	if len(cur) > 0 {
		out = append(out, string(cur))
	}
	return out
}

// ---------- GUI glue ----------

type statusInfo struct {
	phase, model, exitMsg string
	up, managed           bool
	pid, port             int
	sinceSec              int64
	lat                   int64
}

func statusNow() statusInfo {
	var s statusInfo
	eng.mu.Lock()
	s.managed = eng.cmd != nil && eng.cmd.ProcessState == nil
	s.pid, s.port, s.exitMsg = eng.pid, eng.port, eng.exit
	if !eng.started.IsZero() && s.managed {
		s.sinceSec = int64(time.Since(eng.started).Seconds())
	}
	eng.mu.Unlock()
	if s.port == 0 {
		s.port = 8888
	}
	s.up, s.model, s.lat = health(s.port)
	switch {
	case s.up:
		s.phase = "ready"
	case s.managed:
		s.phase = "loading"
	default:
		s.phase = "stopped"
	}
	return s
}

// tryLaunch runs the one-engine checks and starts gufo with the form flags.
func tryLaunch(form map[string]string) error {
	if strings.TrimSpace(form["model"]) == "" {
		return fmt.Errorf("no model selected")
	}
	if v := strings.TrimSpace(form["context"]); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err != nil || n < 0 {
			return fmt.Errorf("context must be a non-negative token count (0 = native)")
		}
	}
	if eng.running() {
		return fmt.Errorf("engine already running - stop it first")
	}
	if pids := gufoPids(); len(pids) > 0 {
		return fmt.Errorf("gufo.exe is already running (pid %v): press Stop, then launch again", pids)
	}
	if pids := procPids("llama-server.exe"); len(pids) > 0 {
		return fmt.Errorf("llama-server running (pid %v): two engines cannot share the memory carve", pids)
	}
	port := 8888
	fmt.Sscanf(strings.TrimSpace(form["port"]), "%d", &port)
	if l, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port)); err != nil {
		return fmt.Errorf("port %d already in use", port)
	} else {
		l.Close()
	}
	setMu.Lock()
	sett.LastForm = form
	setMu.Unlock()
	saveSettings()
	return eng.start(buildArgs(form))
}

func main() {
	if !singleInstance() {
		return
	}
	loadSettings()

	startSampler()
	go func() {
		r := scanModels(false)
		setModels(r)
		post(wmAppModels)
	}()
	guiMain()
}