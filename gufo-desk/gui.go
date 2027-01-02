//go:build windows

package main

// Native Win32 GUI: hand-drawn dark dashboard (GDI, double buffered) plus a
// SysListView32 model table, a log EDIT and two popup dialogs. No browser,
// no web server - one .exe.
import (
	"embed"
	"fmt"
	"io"
	"net/http"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf16"
	"unsafe"
)

var (
	u32           = syscall.NewLazyDLL("user32.dll")
	gdi           = syscall.NewLazyDLL("gdi32.dll")
	comct         = syscall.NewLazyDLL("comctl32.dll")
	cdlg          = syscall.NewLazyDLL("comdlg32.dll")
	shl           = syscall.NewLazyDLL("shell32.dll")
	ole           = syscall.NewLazyDLL("ole32.dll")
	pRegClass     = u32.NewProc("RegisterClassExW")
	pCreateWin    = u32.NewProc("CreateWindowExW")
	pDefProc      = u32.NewProc("DefWindowProcW")
	pShowWin      = u32.NewProc("ShowWindow")
	pGetMsg       = u32.NewProc("GetMessageW")
	pTranslate    = u32.NewProc("TranslateMessage")
	pDispatch     = u32.NewProc("DispatchMessageW")
	pPostQuit     = u32.NewProc("PostQuitMessage")
	pPostMsg      = u32.NewProc("PostMessageW")
	pIsDlg        = u32.NewProc("IsDialogMessageW")
	pTrack        = u32.NewProc("TrackMouseEvent")
	pSetCur       = u32.NewProc("SetCursor")
	pGetCurP      = u32.NewProc("GetCursorPos")
	pS2C          = u32.NewProc("ScreenToClient")
	pInvalid      = u32.NewProc("InvalidateRect")
	pBeginPaint   = u32.NewProc("BeginPaint")
	pEndPaint     = u32.NewProc("EndPaint")
	pSetTimer     = u32.NewProc("SetTimer")
	pGetCliRc     = u32.NewProc("GetClientRect")
	pGetWinRc     = u32.NewProc("GetWindowRect")
	pMoveWin      = u32.NewProc("MoveWindow")
	pSendMsg      = u32.NewProc("SendMessageW")
	pSetWinTxt    = u32.NewProc("SetWindowTextW")
	pGetWinTxt    = u32.NewProc("GetWindowTextW")
	pGetTxtLen    = u32.NewProc("GetWindowTextLengthW")
	pEnableWin    = u32.NewProc("EnableWindow")
	pDestroyWin   = u32.NewProc("DestroyWindow")
	pMsgBox       = u32.NewProc("MessageBoxW")
	pLoadCursor   = u32.NewProc("LoadCursorW")
	pFillRc       = u32.NewProc("FillRect")
	pFrameRc      = u32.NewProc("FrameRect")
	pDrawTxt      = u32.NewProc("DrawTextW")
	pSysMetrics   = u32.NewProc("GetSystemMetrics")
	pSetFocus     = u32.NewProc("SetFocus")
	pGetMod       = k32.NewProc("GetModuleHandleW")
	pCreateFont   = gdi.NewProc("CreateFontW")
	pSolidBrush   = gdi.NewProc("CreateSolidBrush")
	pCreatePen    = gdi.NewProc("CreatePen")
	pCompDC       = gdi.NewProc("CreateCompatibleDC")
	pCompBmp      = gdi.NewProc("CreateCompatibleBitmap")
	pSelectObj    = gdi.NewProc("SelectObject")
	pDeleteObj    = gdi.NewProc("DeleteObject")
	pDeleteDC     = gdi.NewProc("DeleteDC")
	pBitBlt       = gdi.NewProc("BitBlt")
	pSetBkMode    = gdi.NewProc("SetBkMode")
	pSetTxtCol    = gdi.NewProc("SetTextColor")
	pSetBkCol     = gdi.NewProc("SetBkColor")
	pPolyline     = gdi.NewProc("Polyline")
	pPolygon      = gdi.NewProc("Polygon")
	pRoundRgn     = gdi.NewProc("CreateRoundRectRgn")
	pFillRgn      = gdi.NewProc("FillRgn")
	pEllipse      = gdi.NewProc("Ellipse")
	pStock        = gdi.NewProc("GetStockObject")
	pInitComctl   = comct.NewProc("InitCommonControlsEx")
	pGetOpen      = cdlg.NewProc("GetOpenFileNameW")
	pBrowseDir    = shl.NewProc("SHBrowseForFolderW")
	pPathFromID   = shl.NewProc("SHGetPathFromIDListW")
	pParseName    = shl.NewProc("SHParseDisplayName")
	pTaskFree     = ole.NewProc("CoTaskMemFree")
	pDpiAw        = u32.NewProc("SetProcessDpiAwarenessContext")
	pDpiSys       = u32.NewProc("GetDpiForSystem")
	pOpenClip     = u32.NewProc("OpenClipboard")
	pEmptyClip    = u32.NewProc("EmptyClipboard")
	pSetClip      = u32.NewProc("SetClipboardData")
	pCloseClip    = u32.NewProc("CloseClipboard")
	pGlobalAlloc  = k32.NewProc("GlobalAlloc")
	pGlobalLock   = k32.NewProc("GlobalLock")
	pGlobalUnlock = k32.NewProc("GlobalUnlock")
)

const (
	// messages
	wmDestroy    = 0x0002
	wmSize       = 0x0005
	wmSetCur     = 0x0020
	wmPaint      = 0x000F
	wmClose      = 0x0010
	wmErase      = 0x0014
	wmCommand    = 0x0111
	wmSetCursor  = 0x0020
	wmMouseMove  = 0x0200
	wmMouseLeave = 0x02A3
	tmeLeave     = 2
	lvnColClick  = -108 // LVN_COLUMNCLICK (-100 is LVN_ITEMCHANGING and re-sorts on every click)
	wmTimer      = 0x0113
	wmLDown      = 0x0201
	wmNotify     = 0x004E
	wmKeyDown    = 0x0100
	wmCtlSt      = 0x0138
	wmCtlEd      = 0x0133
	wmCtlLb      = 0x0134
	wmSetFont    = 0x0030
	// app messages (wmApp range is free for us)
	wmAppRedraw = 0x8000 + 1
	wmAppLog    = 0x8000 + 2
	wmAppModels = 0x8000 + 3
	// edit / combo
	emSetSel  = 0x00B1
	emReplace = 0x00C2
	emLimit   = 0x00C5
	cbAddStr  = 0x0143
	cbReset   = 0x0144
	cbGetSel  = 0x0147
	cbSetCur  = 0x014E
	// window styles
	wsChild    = 0x40000000
	wsVisible  = 0x10000000
	wsPopup    = 0x80000000
	wsCaption  = 0x00C00000
	wsSysMenu  = 0x00080000
	wsThickFrm = 0x00040000
	wsMinBox   = 0x00020000
	wsBorder   = 0x00800000
	wsClipCh   = 0x02000000
	wsTabStop  = 0x00010000
	wsVScroll  = 0x00200000
	esMulti    = 0x0004
	esAutoV    = 0x0040
	esReadonly = 0x0800
	cbsDropL   = 0x0003
	// listview
	lvmFirst         = 0x1000
	lvmInsItemW      = lvmFirst + 77
	lvmSetItemTxt    = lvmFirst + 116 // LVM_SETITEMTEXTW
	lvmInsColW       = lvmFirst + 97
	lvmDelAll        = lvmFirst + 9
	lvmSetExt        = lvmFirst + 54
	lvmSetColW       = lvmFirst + 30
	lvmSetItemHeight = lvmFirst + 29 // LVM_SETITEMHEIGHT
	lvmSetState      = lvmFirst + 43 // LVM_SETITEMSTATE
	lvsExFullRow     = 0x20
	lvsExDblBuf      = 0x00010000
	lvifText         = 0x0001
	lvsReport        = 0x0001
	lvsSingleSel     = 0x0004
	lvsShowSel       = 0x0008
	lvnItemChg       = -101
	nmDblClk         = -3
	lvisSelected     = 0x0002
	swHide           = 0
	swShow           = 5
)

type rect struct{ l, t, r, b int32 }
type msgT struct {
	hwnd           uintptr
	message        uint32
	_              uint32
	wParam, lParam uintptr
	time           uint32
	ptX, ptY       int32
	_2             uint32
}
type paintps struct {
	hdc        uintptr
	fErase     int32
	rcPaint    rect
	fRestore   int32
	fIncUpdate int32
	rgbReserve [32]byte
}
type wndclassex struct {
	cbSize, style uint32
	lpfn          uintptr
	cbCls, cbWnd  int32
	hInstance     uintptr
	hIcon         uintptr
	hCursor       uintptr
	hbrBackground uintptr
	menu          *uint16
	class         *uint16
	iconSm        uintptr
}
type lvItem struct {
	mask, item, sub  uint32
	state, stateMask uint32
	text             *uint16
	textMax          int32
	image            int32
	param            uintptr
}
type lvCol struct {
	mask, fmt uint32
	cx        int32
	text      *uint16
	sub       int32
	image     int32
	order     int32
}
type nmhdr struct {
	hwndFrom, idFrom uintptr
	code             int32
	_                uint32
}
type nmlv struct {
	hdr                nmhdr
	item, subItem      int32
	newState, oldState uint32
	ptX, ptY           int32
	param              uintptr
}
type point struct{ x, y int32 }

// ---------- palette / fonts ----------
func rgb(r, g, b uint32) uintptr { return uintptr(b<<16 | g<<8 | r) }

var (
	colBg                                                                           = rgb(246, 248, 250)
	colCard                                                                         = rgb(255, 255, 255)
	colField                                                                        = rgb(255, 255, 255)
	colTrack                                                                        = rgb(242, 244, 247)
	colBorder                                                                       = rgb(222, 226, 232)
	colAccent                                                                       = rgb(5, 150, 105)
	colAccent2                                                                      = rgb(4, 120, 87)
	colWarn                                                                         = rgb(180, 83, 9)
	colDanger                                                                       = rgb(190, 24, 60)
	colText                                                                         = rgb(18, 27, 38)
	colSub                                                                          = rgb(91, 100, 114)
	colMuted                                                                        = rgb(125, 134, 148)
	colLine                                                                         = rgb(222, 226, 232)
	colAcc50                                                                        = rgb(236, 253, 245)
	colAcc6                                                                         = rgb(4, 120, 87)
	colWarn50                                                                       = rgb(255, 247, 237)
	colDang50                                                                       = rgb(255, 237, 239)
	colOk                                                                           = rgb(5, 150, 105)
	colOk50                                                                         = rgb(236, 253, 245)
	colCodeBg                                                                       = rgb(18, 24, 33)
	colCodeIn                                                                       = rgb(229, 233, 238)
	colSide                                                                         = rgb(255, 255, 255)
	colSideT                                                                        = rgb(42, 48, 58)
	colSideA                                                                        = rgb(236, 253, 245)
	brBg, brCard, brField, brTrack, brBorder, brAccent, brAccent2, brDanger, brWarn uintptr
	brAcc50, brAcc6, brWarn50, brDang50, brOk50, brLine, brMuted                    uintptr
	brShadow, brHover                                                               uintptr
	hFont, hFontBig, hFontSub, hFontMono, hFontTitle, hFontBold, hFontIcon          uintptr
)
var brSide, brSideAct, brCode uintptr
var brHot1, brHotGhost, brHotDanger uintptr

func initGDI() {
	mk := func(c uintptr) uintptr { r, _, _ := pSolidBrush.Call(c); return r }
	brBg, brCard, brField, brTrack = mk(colBg), mk(colCard), mk(colField), mk(colTrack)
	brBorder, brAccent, brAccent2, brDanger, brWarn = mk(colBorder), mk(colAccent), mk(colAccent2), mk(colDanger), mk(colWarn)
	brSide, brSideAct = mk(colSide), mk(colSideA)
	brCode = mk(colCodeBg)
	brHot1, brHotGhost, brHotDanger = mk(colAcc6), mk(colTrack), mk(colDang50)
	brAcc50, brAcc6, brWarn50, brDang50, brOk50, brLine, brMuted =
		mk(colAcc50), mk(colAcc6), mk(colWarn50), mk(colDang50), mk(colOk50), mk(colLine), mk(colMuted)
	brShadow, brHover = mk(rgb(232, 235, 240)), mk(colTrack)
}
func initFonts() {
	f := func(h int32, weight uint32, face string) uintptr {
		p, _ := syscall.UTF16PtrFromString(face)
		hh := int32(float64(h)*sc + 0.5)
		r, _, _ := pCreateFont.Call(uintptr(hh), 0, 0, 0, uintptr(weight), 0, 0, 0, 1, 0, 0, 5, 0x30, uintptr(unsafe.Pointer(p)))
		return r
	}
	hFont = f(-14, 400, uiFace)
	hFontBig = f(-32, 900, uiFace)
	hFontSub = f(-13, 500, uiFace)
	hFontMono = f(-13, 400, "Consolas")
	hFontTitle = f(-18, 700, uiFace)
	hFontBold = f(-14, 700, uiFace)
	hFontIcon = f(-17, 400, "Segoe MDL2 Assets")
}

//go:embed fonts/Outfit-Regular.ttf fonts/Outfit-Bold.ttf fonts/Outfit-Black.ttf
var outfit embed.FS // Strata's Outfit, one static weight per file

// uiFace is Outfit (Strata's typeface) when GDI accepts the embedded files,
// else Segoe UI.
var uiFace = "Segoe UI"
var pAddFontMem = gdi.NewProc("AddFontMemResourceEx")

func initOutfit() {
	for _, f := range []string{"Regular", "Bold", "Black"} {
		b, err := outfit.ReadFile("fonts/Outfit-" + f + ".ttf")
		if err != nil {
			return
		}
		var n uint32
		if h, _, _ := pAddFontMem.Call(uintptr(unsafe.Pointer(&b[0])), uintptr(len(b)), 0, uintptr(unsafe.Pointer(&n))); h == 0 {
			return
		}
	}
	uiFace = "Outfit"
}

// ---------- UI state ----------
type diskRow struct {
	name      string
	free, tot float64
}
type snap struct {
	phase, model, exitMsg   string
	up, managed             bool
	pid, port               int
	cpu, gpu, gpuGB, gpuTot float64
	engKnown                bool
	engGB                   float64
	ramTot, ramUsed         float64
	disks                   []diskRow
	uptime                  int64
	sinceSec                int64
	lat                     int64
	genTps, preTps          float64 // last request's decode / prefill speed
	genTok, preTok          int64   // totals since the engine started
}

var (
	hwndMain                               uintptr
	listH                                  uintptr
	logH                                   uintptr
	findH                                  uintptr
	emptyH                                 uintptr
	scanning                               = true
	shown                                  []int // table row -> index in uiModels after the filter
	hInst                                  uintptr
	uiMu                                   sync.Mutex
	curS                                   snap
	cpuHis, gpuHis, engHis, ramHis, genHis []float64
	uiModels                               []Model
	selIdx                                 = -1
	hotID                                  = 0
	sortCol                                = -1
	sortAsc                                = true
	curTab                                 = 0
	scanInfo                               = "scanning models..."
	pendMu                                 sync.Mutex
	pendLog                                []string
)

func post(m uintptr)      { pPostMsg.Call(hwndMain, m, 0, 0) }
func smx(i uintptr) int32 { r, _, _ := pSysMetrics.Call(i); return int32(r) }

var sc float64 = 1

func si(v int32) int32 { return int32(float64(v)*sc + 0.5) }
func brushOf(c uintptr) uintptr {
	switch c {
	case colAccent:
		return brAccent
	case colWarn:
		return brWarn
	case colDanger:
		return brDanger
	case colAccent2:
		return brAccent2
	case colOk:
		return brAccent2
	}
	return brMuted
}
func fillEllipse(hdc uintptr, r rect, br uintptr) {
	nullPen, _, _ := pStock.Call(5)
	op, _, _ := pSelectObj.Call(hdc, nullPen)
	ob, _, _ := pSelectObj.Call(hdc, br)
	pEllipse.Call(hdc, uintptr(r.l), uintptr(r.t), uintptr(r.r), uintptr(r.b))
	pSelectObj.Call(hdc, ob)
	pSelectObj.Call(hdc, op)
}

// fmtSize formats a byte count.
func fmtSize(b float64) string {
	if tb := b / (1 << 40); tb >= 1 {
		return fmt.Sprintf("%.2f TB", tb)
	}
	if b < 1<<30 {
		return fmt.Sprintf("%.0f MB", b/(1<<20))
	}
	return fmt.Sprintf("%.0f GB", b/(1<<30))
}

// fmtCtx formats a token context size the way the table wants it.
func fmtCtx(n int64) string {
	if n <= 0 {
		return ""
	}
	if n >= 1024 && n%1024 == 0 {
		return fmt.Sprintf("%dK", n/1024)
	}
	return fmt.Sprintf("%d", n)
}

// effCtx is the context the engine will use for this model: saved override,
// else the GGUF native value.
func effCtx(m Model) string {
	if o := ctxOverride(m.Path); o != "" {
		n, _ := strconv.ParseInt(o, 10, 64)
		if n == 0 {
			return "native"
		}
		return fmtCtx(n)
	}
	return fmtCtx(m.Ctx)
}

// shortModel trims a served model id to the readable part:
// "unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL" -> "Qwen3.8-Flash-Next-GGUF".
func shortModel(s string) string {
	if i := strings.LastIndexAny(s, `/\`); i >= 0 {
		s = s[i+1:]
	}
	if i := strings.IndexByte(s, ':'); i > 0 {
		s = s[:i]
	}
	return s
}
func famLabel(f string) string {
	switch f {
	case "fn":
		return "Flash"
	case "27b":
		return "27B"
	case "a3b":
		return "A3B"
	case "vl4b":
		return "VL 4B"
	}
	return "Other"
}
func max32(a, b int32) int32 {
	if a > b {
		return a
	}
	return b
}
func setModels(r *scanResult) {
	uiMu.Lock()
	uiModels = r.Models
	scanning = false
	scanInfo = fmt.Sprintf("%d models - scan %d ms", len(r.Models), r.Ms)
	uiMu.Unlock()
}
func push(h []float64, v float64) []float64 {
	h = append(h, v)
	if n := len(h); n > 120 {
		h = h[n-120:]
	}
	return h
}
func pollLoop() {
	var logSeq int64
	for range time.Tick(time.Second) {
		m := sample()
		st := statusNow()
		gb := func(k string) float64 { f, _ := m[k].(float64); return f }
		uiMu.Lock()
		curS = snap{
			phase: st.phase, model: st.model, exitMsg: st.exitMsg,
			up: st.up, managed: st.managed, pid: st.pid, port: st.port,
			sinceSec: st.sinceSec,
			lat:      st.lat,
			cpu:      gb("cpu"), gpu: gb("gpu"), gpuGB: gb("gpuMemGB"), gpuTot: gb("gpuTotGB"),
			engGB: gb("engineRamGB"), engKnown: m["engineRamGB"] != nil,
			uptime: int64(m["uptime"].(uintptr)),
		}
		if t, ok := m["ramTotal"].(uint64); ok {
			curS.ramTot = float64(t) / (1 << 30)
		}
		if a, ok := m["ramAvail"].(uint64); ok {
			curS.ramUsed = curS.ramTot - float64(a)/(1<<30)
		}
		if ds, ok := m["disks"].([]map[string]any); ok {
			curS.disks = curS.disks[:0]
			for _, d := range ds {
				n, _ := d["name"].(string)
				fr, _ := d["free"].(uint64)
				tt, _ := d["total"].(uint64)
				curS.disks = append(curS.disks, diskRow{n, float64(fr) / (1 << 30), float64(tt) / (1 << 30)})
			}
		}
		cpuHis = push(cpuHis, curS.cpu)
		gpuHis = push(gpuHis, curS.gpu)
		engHis = push(engHis, curS.engGB)
		ramHis = push(ramHis, 100*curS.ramUsed/maxF(curS.ramTot, 1))
		uiMu.Unlock()
		if st.up {
			g, p, gt, pt := engineMetrics(st.port)
			uiMu.Lock()
			curS.genTps, curS.preTps, curS.genTok, curS.preTok = g, p, gt, pt
			genHis = push(genHis, g)
			uiMu.Unlock()
		}
		if lines, n := eng.logSince(logSeq); len(lines) > 0 {
			logSeq = n
			pendMu.Lock()
			pendLog = append(pendLog, lines...)
			if len(pendLog) > 400 {
				pendLog = pendLog[len(pendLog)-400:]
			}
			pendMu.Unlock()
			post(wmAppLog)
		}
		post(wmAppRedraw)
	}
}
func maxF(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

// engineMetrics reads the llama-compatible /metrics counters of a running
// engine: decode tok/s, prefill tok/s and their lifetime totals.
func engineMetrics(port int) (gen, pre float64, genTok, preTok int64) {
	c := &http.Client{Timeout: 900 * time.Millisecond}
	r, err := c.Get(fmt.Sprintf("http://127.0.0.1:%d/metrics", port))
	if err != nil {
		return
	}
	defer r.Body.Close()
	b, err := io.ReadAll(io.LimitReader(r.Body, 64<<10))
	if err != nil {
		return
	}
	for _, l := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(l, " ")
		if !ok {
			continue
		}
		switch k {
		case "llamacpp:predicted_tokens_seconds":
			gen, _ = strconv.ParseFloat(strings.TrimSpace(v), 64)
		case "llamacpp:prompt_tokens_seconds":
			pre, _ = strconv.ParseFloat(strings.TrimSpace(v), 64)
		case "llamacpp:tokens_predicted_total":
			genTok, _ = strconv.ParseInt(strings.TrimSpace(v), 10, 64)
		case "llamacpp:prompt_tokens_total":
			preTok, _ = strconv.ParseInt(strings.TrimSpace(v), 10, 64)
		}
	}
	return
}

// copyText puts s on the clipboard.
func copyText(s string) bool {
	u := utf16.Encode([]rune(s))
	h, _, _ := pGlobalAlloc.Call(0x42, uintptr((len(u)+1)*2)) // GMEM_MOVEABLE|GMEM_ZEROINIT
	if h == 0 {
		return false
	}
	dst, _, _ := pGlobalLock.Call(h)
	if dst == 0 {
		return false
	}
	copy(unsafe.Slice((*uint16)(unsafe.Pointer(dst)), len(u)), u)
	pGlobalUnlock.Call(h)
	ok := false
	if r, _, _ := pOpenClip.Call(hwndMain); r != 0 {
		pEmptyClip.Call()
		r, _, _ := pSetClip.Call(13, h)
		ok = r != 0 // CF_UNICODETEXT; the system owns h now
		pCloseClip.Call()
	}
	return ok
}

func ptr(s string) *uint16     { p, _ := syscall.UTF16PtrFromString(s); return p }
func setT(h uintptr, s string) { pSetWinTxt.Call(h, uintptr(unsafe.Pointer(ptr(s)))) }
func getT(h uintptr) string {
	n, _, _ := pGetTxtLen.Call(h)
	if n == 0 {
		return ""
	}
	b := make([]uint16, n+1)
	pGetWinTxt.Call(h, uintptr(unsafe.Pointer(&b[0])), n+1)
	return syscall.UTF16ToString(b)
}

// msgOwner keeps message boxes above whichever window the user is in.
func msgOwner() uintptr {
	switch {
	case dlgLaunch != nil:
		return dlgLaunch.hwnd
	case dlgSet != nil:
		return dlgSet.hwnd
	case dlgModel != nil:
		return dlgModel.hwnd
	}
	return hwndMain
}
func alert(s string) {
	pMsgBox.Call(msgOwner(), uintptr(unsafe.Pointer(ptr(s))), uintptr(unsafe.Pointer(ptr("Gufo Desk"))), 0x30)
}

// confirm asks a yes/no question and reports whether the user chose Yes.
func confirm(s string) bool {
	r, _, _ := pMsgBox.Call(msgOwner(), uintptr(unsafe.Pointer(ptr(s))), uintptr(unsafe.Pointer(ptr("Gufo Desk"))), 0x34) // MB_YESNO|MB_ICONWARNING
	return r == 6                                                                                                         // IDYES
}

// ---------- main window ----------
const (
	idLaunch = iota + 1
	idStop
	idSettings
	idTabM
	idTabL
	idRescan
	idModelSet
	idCopy
	idClearFilter
)

type btn struct {
	r     rect
	id    int
	label string
	style int // 0 ghost, 1 primary, 2 danger, 3 sidebar item
}

type contentLayout struct {
	cards []rect
	diskY int32
	body  rect
}

// contentLayout keeps the dashboard grid responsive instead of letting five
// cards compress into unusable slivers on narrower windows.
func layoutContent(w, h int32) contentLayout {
	left := sideW() + si(24)
	avail := w - left - si(24)
	if avail < si(100) {
		avail = si(100)
	}
	cols, gap := int32(5), si(12)
	for cols > 1 && avail/cols < si(140) {
		cols--
	}
	cw := (avail - gap*(cols-1)) / cols
	cards := make([]rect, 0, 5)
	for i := int32(0); i < 5; i++ {
		x := left + (i%cols)*(cw+gap)
		y := si(80) + (i/cols)*(si(120)+si(10))
		cards = append(cards, rc(x, y, cw, si(120)))
	}
	rows := (len(cards) + int(cols) - 1) / int(cols)
	next := si(80) + int32(rows)*(si(120)+si(10))
	body := rc(left, next+si(38), w-si(24), h-si(56))
	if body.b < body.t {
		body.b = body.t + si(120)
	}
	return contentLayout{cards: cards, diskY: next, body: body}
}

func layoutMain(w, h int32) (hdr, tabs []btn) {
	g := si(6)
	b1, b2, b3, b4 := si(80), si(62), si(78), si(124)
	// the avatar circle sits past the buttons at the far right of the top bar
	av := si(32) + si(16)
	mk := func(x, y, wd, ht int32, id int, label string, style int) btn {
		return btn{r: rc(x, si(y), wd, si(ht)), id: id, label: label, style: style}
	}
	hdr = append(hdr,
		mk(w-av-b1, 14, b1, 36, idSettings, "Settings", 0),
		mk(w-av-b1-g-b2, 14, b2, 36, idStop, "Stop", 2),
		mk(w-av-b1-g-b2-g-b3, 14, b3, 36, idLaunch, "Launch", 1),
		mk(w-av-b1-g-b2-g-b3-g-b4, 14, b4, 36, idCopy, "Copy endpoint", 0))
	sn := si(216)
	tabs = append(tabs,
		mk(si(12), 108, sn, 44, idTabM, "Dashboard", 3),
		mk(si(12), 156, sn, 44, idTabL, "Engine log", 3),
		mk(si(12), 208, sn, 44, idRescan, "Rescan models", 3),
		mk(si(12), 256, sn, 44, idModelSet, "Model settings", 3))
	b := bodyRect(w, h)
	hdr = append(hdr, mk(b.r-si(62), b.t+si(15), si(40), si(20), idClearFilter, "×", 0))
	return
}

// sideW is the sidebar width in device pixels (w-72.5 in the reference UI).
func sideW() int32                 { return si(240) }
func clearVisible() bool           { return curTab == 0 && findH != 0 }
func inBtn(b btn, x, y int32) bool { return x >= b.r.l && x < b.r.r && y >= b.r.t && y < b.r.b }
func rc(x, y, w, h int32) rect     { return rect{x, y, x + w, y + h} }

// drc is rc in 96-DPI design units; every dialog coordinate goes through si()
// so the popups scale like the main window.
func drc(x, y, w, h int32) rect { return rc(si(x), si(y), si(w), si(h)) }
func createChild(class, text string, style uintptr, x, y, w, h int32, parent uintptr) uintptr {
	r, _, _ := pCreateWin.Call(0, uintptr(unsafe.Pointer(ptr(class))), uintptr(unsafe.Pointer(ptr(text))),
		style, uintptr(x), uintptr(y), uintptr(w), uintptr(h), parent, 0, hInst, 0)
	return r
}
func fmtErr(what string) {
	e, _, _ := k32.NewProc("GetLastError").Call()
	alert(fmt.Sprintf("%s: error %d", what, e))
}
func createMainWindow() {
	r, _, _ := pCreateWin.Call(0,
		uintptr(unsafe.Pointer(ptr("gufoDeskMain"))),
		uintptr(unsafe.Pointer(ptr("Gufo Desk"))),
		wsVisible|wsClipCh|wsCaption|wsSysMenu|wsThickFrm|wsMinBox,
		uintptr(max32(smx(0)/2-si(530), 0)), uintptr(max32(smx(1)/2-si(370), 0)), uintptr(si(1060)), uintptr(si(740)),
		0, 0, hInst, 0)
	hwndMain = r

	if r == 0 {
		fmtErr("CreateWindow main failed")
	}
	listH = createChild("SysListView32", "", wsChild|wsVisible|lvsReport|lvsSingleSel|lvsShowSel, si(14), si(238), si(1000), si(400), hwndMain)

	pSendMsg.Call(listH, lvmSetExt, lvsExFullRow|lvsExDblBuf, lvsExFullRow|lvsExDblBuf)
	pSendMsg.Call(listH, wmSetFont, hFont, 1)
	for i, cx := range listCols {
		lc := lvCol{mask: 0xF, cx: si(cx), text: ptr(listColTitles[i]), sub: int32(i)}
		pSendMsg.Call(listH, lvmInsColW, uintptr(i), uintptr(unsafe.Pointer(&lc)))
	}
	pSendMsg.Call(listH, lvmSetItemHeight, ^uintptr(0), uintptr(si(42)))
	logH = createChild("EDIT", "", wsChild|wsVScroll|esMulti|esAutoV|esReadonly, si(14), si(238), si(1000), si(400), hwndMain)
	pSendMsg.Call(logH, wmSetFont, hFontMono, 1)
	pSendMsg.Call(logH, emLimit, 1<<20, 0)
	pSendMsg.Call(logH, emSetSel, ^uintptr(0), ^uintptr(0))
	pShowWin.Call(logH, swHide)
	setT(logH, "\r\n")
	// filter box above the model table
	findH = createChild("EDIT", "", wsChild|wsVisible|esAutoV|wsTabStop, si(14), si(14), si(220), si(26), hwndMain)
	pSendMsg.Call(findH, wmSetFont, hFont, 1)
	pSendMsg.Call(findH, emLimit, 64, 0)
	pSendMsg.Call(findH, 0x1501, 1, uintptr(unsafe.Pointer(ptr("Filter models")))) // EM_SETCUEBANNER
	emptyH = createChild("STATIC", "", wsChild|wsVisible|esMulti|esReadonly, 0, 0, 0, 0, hwndMain)
	pSendMsg.Call(emptyH, wmSetFont, hFontSub, 1)
	pShowWin.Call(emptyH, swHide)
	layoutChildren()
}

// bodyInner is the card area left for the table once the filter row is drawn.
func bodyInner(w, h int32) rect {
	b := bodyRect(w, h)
	return rc(b.l+si(1), b.t+si(48), b.r-b.l-si(2), b.b-b.t-si(50))
}
func layoutChildren() {
	if hwndMain == 0 {
		return
	}
	var r rect
	pGetCliRc.Call(hwndMain, uintptr(unsafe.Pointer(&r)))
	b := bodyRect(r.r, r.b)
	i := bodyInner(r.r, r.b)
	pMoveWin.Call(listH, uintptr(i.l), uintptr(i.t), uintptr(i.r-i.l), uintptr(i.b-i.t), 1)
	pMoveWin.Call(logH, uintptr(b.l+si(1)), uintptr(b.t+si(1)), uintptr(b.r-b.l-si(2)), uintptr(b.b-b.t-si(2)), 1)
	pMoveWin.Call(findH, uintptr(b.r-si(292)), uintptr(b.t+si(14)), uintptr(si(220)), uintptr(si(26)), 1)
	if emptyH != 0 {
		w := b.r - b.l - si(48)
		if w > si(360) {
			w = si(360)
		}
		pMoveWin.Call(emptyH, uintptr(b.l+si(24)), uintptr(b.t+si(58)), uintptr(w), uintptr(si(90)), 1)
	}
	fitColumns(i.r - i.l)
}

// fitColumns scales the design column widths to the list width so the table
// never needs a horizontal scrollbar.
func fitColumns(w int32) {
	if listH == 0 {
		return
	}
	var design int32
	for _, cx := range listCols {
		design += si(cx)
	}
	if design == 0 {
		return
	}
	// The list draws its own vertical scrollbar, so leave room for it.
	w -= smx(2)
	var used int32
	for i, cx := range listCols {
		cw := si(cx) * w / design
		if i == len(listCols)-1 {
			cw = w - used
		}
		used += cw
		pSendMsg.Call(listH, lvmSetColW, uintptr(i), uintptr(cw))
	}
}
func bodyRect(w, h int32) rect {
	return layoutContent(w, h).body
}

var listCols = []int32{380, 100, 84, 76, 80, 150}
var listColTitles = []string{"Model", "Quant", "Size", "Ctx", "Family", "Extras"}

func fillList() {
	uiMu.Lock()
	ms := append([]Model(nil), uiModels...)
	sel := selIdx
	scan := scanning
	uiMu.Unlock()
	q := strings.ToLower(getT(findH))
	shown = shown[:0]
	for i, m := range ms {
		if q != "" && !strings.Contains(strings.ToLower(m.Name+" "+m.Quant+" "+m.Family), q) {
			continue
		}
		shown = append(shown, i)
	}
	emptyText := ""
	switch {
	case scan:
		emptyText = "Scanning model folders..."
	case q != "":
		emptyText = "No models match your search.\nTry clearing the filter or using a different name."
	case len(ms) == 0:
		emptyText = "No models found.\nAdd a GGUF file to one of the configured folders, then rescan."
	}
	if emptyH != 0 {
		if emptyText == "" {
			pShowWin.Call(emptyH, swHide)
		} else {
			setT(emptyH, emptyText)
			pShowWin.Call(emptyH, swShow)
		}
	}
	pSendMsg.Call(listH, lvmDelAll, 0, 0)
	for row, i := range shown {
		m := ms[i]
		it := lvItem{mask: lvifText, item: uint32(row), text: ptr("  " + m.Name)}
		pSendMsg.Call(listH, lvmInsItemW, 0, uintptr(unsafe.Pointer(&it)))
		lvSub(int32(row), 1, m.Quant)
		lvSub(int32(row), 2, fmtSize(float64(m.Size)))
		lvSub(int32(row), 3, effCtx(m))
		lvSub(int32(row), 4, famLabel(m.Family))
		lvSub(int32(row), 5, extrasOf(m))
	}
	for row, i := range shown {
		if i == sel {
			lvSelect(int32(row))
		}
	}
	pSendMsg.Call(listH, lvmSetItemHeight, ^uintptr(0), uintptr(si(42)))
}
func lvSub(i, col int32, s string) {
	if s == "" {
		return
	}
	it := lvItem{mask: lvifText, item: uint32(i), sub: uint32(col), text: ptr(s)}
	pSendMsg.Call(listH, lvmSetItemTxt, uintptr(i), uintptr(unsafe.Pointer(&it)))
}
func lvSelect(i int32) {
	it := lvItem{item: uint32(i), state: 3, stateMask: 3} // LVIS_SELECTED|LVIS_FOCUSED
	pSendMsg.Call(listH, lvmSetState, uintptr(i), uintptr(unsafe.Pointer(&it)))
}
func appendLog() {
	pendMu.Lock()
	ls := pendLog
	pendLog = nil
	pendMu.Unlock()
	if len(ls) == 0 || logH == 0 {
		return
	}
	text := strings.Join(ls, "\r\n") + "\r\n"
	pSendMsg.Call(logH, emSetSel, ^uintptr(0), ^uintptr(0))
	pSendMsg.Call(logH, emReplace, 0, uintptr(unsafe.Pointer(ptr(text))))
	pSendMsg.Call(logH, 0x0115, 0x07, 0) // WM_VSCROLL, SB_BOTTOM
}
func fmtGB(gb float64) string {
	if gb >= 1024 {
		return fmt.Sprintf("%.1f TB", gb/1024)
	}
	return fmt.Sprintf("%.1f GB", gb)
}
func fmtDur(sec int64) string {
	d := sec / 86400
	h := sec % 86400 / 3600
	m := sec % 3600 / 60
	switch {
	case d > 0:
		return fmt.Sprintf("%dd %dh", d, h)
	case h > 0:
		return fmt.Sprintf("%dh %dm", h, m)
	default:
		return fmt.Sprintf("%dm", m)
	}
}
func clickMain(lp uintptr) {
	x := int32(int16(uint16(lp)))
	y := int32(int16(uint16(lp >> 16)))
	var r rect
	pGetCliRc.Call(hwndMain, uintptr(unsafe.Pointer(&r)))
	hdr, tabs := layoutMain(r.r, r.b)
	for _, b := range append(hdr, tabs...) {
		if b.id == idClearFilter && !clearVisible() {
			continue
		}
		if !inBtn(b, x, y) {
			continue
		}
		switch b.id {
		case idLaunch:
			if eng.running() {
				alert("Engine already running - stop it first.")
			} else {
				openLaunch()
			}
		case idStop:
			if !eng.running() {
				pids := gufoPids()
				if len(pids) == 0 {
					alert("Engine is not running.")
					return
				}
				if !confirm(fmt.Sprintf("gufo.exe (pid %v) was not started by Gufo Desk.\nStop it so a new launch can use the new context?", pids)) {
					return
				}
			}
			if err := eng.stop(); err != nil {
				alert(err.Error())
			}
		case idSettings:
			openSettings()
		case idTabM, idTabL:
			curTab = b.id - idTabM
			show := []uintptr{listH, logH}[curTab]
			hide := []uintptr{logH, listH}[curTab]
			pShowWin.Call(hide, swHide)
			pShowWin.Call(show, swShow)
			pShowWin.Call(findH, []uintptr{swShow, swHide}[curTab])
		case idCopy:
			uiMu.Lock()
			port := curS.port
			uiMu.Unlock()
			if port == 0 {
				port = 8888
			}
			if !copyText(fmt.Sprintf("http://127.0.0.1:%d/v1", port)) {
				alert("Clipboard is busy - try again.")
			}
		case idClearFilter:
			setT(findH, "")
			fillList()
			pSetFocus.Call(findH)
		case idRescan:
			uiMu.Lock()
			scanning = true
			scanInfo = "rescanning..."
			uiMu.Unlock()
			go func() {
				setModels(scanModels(true))
				post(wmAppModels)
			}()
		case idModelSet:
			openModelSet()
		}
		pInvalid.Call(hwndMain, 0, 0)
		return
	}
}
func notifyMain(lp uintptr) uintptr {
	nm := (*nmlv)(unsafe.Pointer(lp))
	if nm.hdr.hwndFrom != listH && nm.hdr.hwndFrom != lvHeader() {
		return 0
	}
	switch nm.hdr.code {
	case lvnColClick:
		sortByCol(int(nm.subItem))
		fillList()
	case nmDblClk:
		if selIdx >= 0 {
			openLaunch()
		}
	case lvnItemChg:
		if nm.newState&lvisSelected != 0 && int(nm.item) < len(shown) {
			uiMu.Lock()
			selIdx = shown[nm.item]
			uiMu.Unlock()
			pInvalid.Call(hwndMain, 0, 0)
		}
	}
	return 0
}
func wndMain(hwnd, m, wp, lp uintptr) uintptr {
	switch m {
	case wmPaint:
		return paintMainWnd(hwnd)
	case wmErase:
		return 1
	case wmSize:
		var wr rect
		pGetWinRc.Call(hwnd, uintptr(unsafe.Pointer(&wr)))
		ow, oh := wr.r-wr.l, wr.b-wr.t
		nw, nh := max32(ow, si(1000)), max32(oh, si(700))
		if nw != ow || nh != oh {
			pMoveWin.Call(hwnd, uintptr(wr.l), uintptr(wr.t), uintptr(nw), uintptr(nh), 1)
		}
		layoutChildren()
		pInvalid.Call(hwnd, 0, 0)
		return 0
	case wmClose:
		if eng.running() {
			_ = eng.stop()
		}
		pDestroyWin.Call(hwnd)
		return 0
	case wmDestroy:
		pPostQuit.Call(0)
		return 0
	case wmLDown:
		clickMain(lp)
		return 0
	case wmMouseMove:
		hoverMain(lp)
		return 0
	case wmMouseLeave:
		hotset(0)
		return 0
	case wmSetCursor:
		if overBtnCursor() {
			return 1
		}
		if wp != hwnd && hotID != 0 {
			hotset(0)
		}
	case wmNotify:
		return notifyMain(lp)
	case wmAppRedraw:
		pInvalid.Call(hwnd, 0, 0)
		return 0
	case wmAppLog:
		appendLog()
		return 0
	case wmAppModels:
		fillList()
		return 0
	case wmCommand:
		if lp == findH && wp>>16 == 0x300 { // EN_CHANGE: refilter as the user types
			fillList()
			return 0
		}
	case wmCtlSt:
		if lp == logH {
			return ctlColorLog(wp)
		}
	case wmCtlEd, wmCtlLb:
		if lp == logH {
			return ctlColorLog(wp)
		}
		return ctlColor(wp, true)
	}
	r, _, _ := pDefProc.Call(hwnd, m, wp, lp)
	return r
}
func ctlColor(hdc uintptr, edit bool) uintptr {
	pSetTxtCol.Call(hdc, colText)
	if edit {
		pSetBkCol.Call(hdc, colField)
		return brField
	}
	pSetBkMode.Call(hdc, 1)
	return brBg
}

// ctlColorLog paints the engine log as a dark code block.
func ctlColorLog(hdc uintptr) uintptr {
	pSetTxtCol.Call(hdc, colCodeIn)
	pSetBkCol.Call(hdc, colCodeBg)
	return brCode
}

// ---------- painting ----------
const (
	dtCenter = 0x01   // DT_CENTER
	dtRight  = 0x02   // DT_RIGHT
	dtVCent  = 0x04   // DT_VCENTER
	dtSingle = 0x20   // DT_SINGLELINE (0x02 here is DT_RIGHT and silently breaks left alignment)
	dtEllip  = 0x8000 // DT_END_ELLIPSIS
)

func fillRc(hdc uintptr, r rect, br uintptr) { pFillRc.Call(hdc, uintptr(unsafe.Pointer(&r)), br) }
func frameR(hdc uintptr, r rect, br uintptr) { pFrameRc.Call(hdc, uintptr(unsafe.Pointer(&r)), br) }

// roundRc fills a rounded rect. GDI does not anti-alias, but at card radii the
// stair-step corner still reads as the rounded-2xl panels of the reference UI.
func roundRc(hdc uintptr, r rect, rad int32, br uintptr) {
	rg, _, _ := pRoundRgn.Call(uintptr(r.l), uintptr(r.t), uintptr(r.r), uintptr(r.b), uintptr(rad), uintptr(rad))
	if rg == 0 {
		fillRc(hdc, r, br)
		return
	}
	pFillRgn.Call(hdc, rg, br)
	pDeleteObj.Call(rg)
}

// panel fills a rounded box with a 1px border, all GDI gives us without AA.
func panel(hdc uintptr, r rect, rad int32, border, fill uintptr) {
	roundRc(hdc, r, rad, border)
	i := si(1)
	roundRc(hdc, rect{r.l + i, r.t + i, r.r - i, r.b - i}, max32(rad-i, 0), fill)
}

// card is the TailAdmin panel: white fill, 1px gray-200 border, rounded corners.
func card(hdc uintptr, r rect, rad int32) {
	roundRc(hdc, rc(r.l+si(1), r.t+si(2), r.r+si(2), r.b+si(2)), rad, brShadow)
	panel(hdc, r, rad, brBorder, brCard)
}

// pill fills a fully rounded chip: badges, status pills, progress bars.
func pill(hdc uintptr, r rect, br uintptr) { roundRc(hdc, r, (r.b-r.t)/2, br) }
func txt(hdc uintptr, s string, r rect, col, font uintptr, flags uint32) {
	pSelectObj.Call(hdc, font)
	pSetTxtCol.Call(hdc, col)
	pSetBkMode.Call(hdc, 1)
	pDrawTxt.Call(hdc, uintptr(unsafe.Pointer(ptr(s))), ^uintptr(0), uintptr(unsafe.Pointer(&r)), uintptr(flags))
}
func drawBtn(hdc uintptr, b btn, active, engineUp bool) {
	hot := hotID == b.id
	rad := si(10)
	if b.id == idStop && !eng.running() && !engineUp {
		// Nothing to stop: draw it muted so it does not look clickable.
		panel(hdc, b.r, rad, brBorder, brCard)
		txt(hdc, b.label, b.r, colMuted, hFontBold, dtSingle|dtVCent|dtCenter)
		return
	}
	switch b.style {
	case 1:
		if hot {
			roundRc(hdc, b.r, rad, brAcc6)
		} else {
			roundRc(hdc, b.r, rad, brAccent)
		}
		txt(hdc, b.label, b.r, 0xFFFFFF, hFontBold, dtSingle|dtVCent|dtCenter)
	case 2:
		roundRc(hdc, b.r, rad, brHotDanger)
		txt(hdc, b.label, b.r, colDanger, hFontBold, dtSingle|dtVCent|dtCenter)
	case 3:
		if active {
			roundRc(hdc, b.r, rad, brSideAct)
			roundRc(hdc, rc(b.r.l, b.r.t+si(10), b.r.l+si(3), b.r.b-si(10)), si(2), brAccent)
		} else if hot {
			roundRc(hdc, b.r, rad, brTrack)
		}
		fg := colSideT
		if active {
			fg = colAccent
		}
		ico := map[int]string{idTabM: "\uE80F", idTabL: "\uE7C3", idRescan: "\uE72C", idModelSet: "\uE713"}[b.id]
		txt(hdc, ico, rc(b.r.l+si(16), b.r.t, si(20), b.r.b-b.r.t), fg, hFontIcon, dtSingle|dtVCent)
		f := hFont
		if active {
			f = hFontBold
		}
		txt(hdc, b.label, rc(b.r.l+si(44), b.r.t, b.r.r-b.r.l-si(56), b.r.b-b.r.t), fg, f, dtSingle|dtVCent|dtEllip)
	default:
		fill := brCard
		if hot {
			fill = brTrack
		}
		panel(hdc, b.r, rad, brLine, fill)
		txt(hdc, b.label, b.r, colSideT, hFontBold, dtSingle|dtVCent|dtCenter)
	}
}
func spark(hdc uintptr, r rect, his []float64, col uintptr) {
	if len(his) < 2 {
		return
	}
	mx := 0.0
	for _, v := range his {
		if v > mx {
			mx = v
		}
	}
	if mx <= 0 {
		return // flat zero series: a down-at-the-floor line reads as a stray rule
	}
	pts := make([]point, len(his))
	for i, v := range his {
		pts[i] = point{
			r.l + 1 + int32(i*int(r.r-r.l-2)/(len(his)-1)),
			r.b - 2 - int32(v/mx*float64(r.b-r.t-4)),
		}
	}
	pen, _, _ := pCreatePen.Call(0, 2, col)
	old, _, _ := pSelectObj.Call(hdc, pen)
	pPolyline.Call(hdc, uintptr(unsafe.Pointer(&pts[0])), uintptr(len(pts)))
	pSelectObj.Call(hdc, old)
	pDeleteObj.Call(pen)
}
func drawCard(hdc uintptr, r rect, title, big, sub string, frac float64, his []float64) {
	card(hdc, r, si(20))
	ico := map[string]string{"CPU": "\uE950", "Memory": "\uE8F8", "GPU": "\uE7B8", "Generating": "\uE945", "Engine RAM": "\uE8D7"}[title]
	if ico != "" {
		ir := rc(r.r-si(38), r.t+si(14), si(24), si(24))
		roundRc(hdc, ir, si(8), brAcc50)
		txt(hdc, ico, ir, colAccent, hFontIcon, dtSingle|dtVCent|dtCenter)
	}
	txt(hdc, title, rc(r.l+si(20), r.t+si(16), r.r-r.l-si(70), si(18)), colSub, hFontSub, dtSingle|dtEllip)
	txt(hdc, big, rc(r.l+si(20), r.t+si(32), r.r-r.l-si(40), si(34)), colText, hFontBig, dtSingle|dtEllip)
	if sub != "" {
		txt(hdc, sub, rc(r.l+si(20), r.t+si(66), r.r-r.l-si(40), si(18)), colMuted, hFontSub, dtSingle|dtEllip)
	}
	track := rc(r.l+si(20), r.t+si(88), r.r-r.l-si(40), si(8))
	pill(hdc, track, brTrack)
	if frac > 1 {
		frac = 1
	}
	if frac > 0.01 {
		pill(hdc, rc(track.l, track.t, int32(float64(track.r-track.l)*frac), track.b-track.t), brAccent)
	}
	spark(hdc, rc(r.l+si(20), r.t+si(98), r.r-r.l-si(40), si(14)), his, colAccent)
}
func paintMainWnd(hwnd uintptr) uintptr {
	var ps paintps
	hdc, _, _ := pBeginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
	var r rect
	pGetCliRc.Call(hwnd, uintptr(unsafe.Pointer(&r)))
	w, h := r.r, r.b
	mem, _, _ := pCompDC.Call(hdc)
	bmp, _, _ := pCompBmp.Call(hdc, uintptr(w), uintptr(h))
	old, _, _ := pSelectObj.Call(mem, bmp)
	paintScene(mem, w, h)
	pBitBlt.Call(hdc, 0, 0, uintptr(w), uintptr(h), mem, 0, 0, 0xCC0020)
	pSelectObj.Call(mem, old)
	pDeleteObj.Call(bmp)
	pDeleteDC.Call(mem)
	pEndPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
	return 0
}
func paintScene(hdc uintptr, w, h int32) {
	fillRc(hdc, rc(0, 0, w, h), brBg)
	uiMu.Lock()
	s := curS
	info := scanInfo
	sel := selIdx
	var selM *Model
	if sel >= 0 && sel < len(uiModels) {
		m := uiModels[sel]
		selM = &m
	}
	cpu := append([]float64(nil), cpuHis...)
	gpu := append([]float64(nil), gpuHis...)
	eng := append([]float64(nil), engHis...)
	ram := append([]float64(nil), ramHis...)
	gen := append([]float64(nil), genHis...)
	total := len(uiModels)
	uiMu.Unlock()
	side := sideW()
	cl := layoutContent(w, h)
	sbh := si(40)
	hdrH := si(64)
	// sidebar: white panel, 1px right border, brand mark + menu label
	fillRc(hdc, rc(0, 0, side, h), brCard)
	fillRc(hdc, rc(side-si(1), 0, si(1), h), brBorder)
	mark := rc(si(20), si(18), si(36), si(36))
	roundRc(hdc, mark, si(10), brAccent)
	txt(hdc, "G", mark, 0xFFFFFF, hFontTitle, dtSingle|dtVCent|dtCenter)
	txt(hdc, "gufo desk", rc(si(66), si(18), side-si(80), si(18)), colText, hFontBold, dtSingle|dtVCent)
	txt(hdc, "local llama engine", rc(si(66), si(36), side-si(80), si(16)), colSub, hFontSub, dtSingle|dtVCent)
	txt(hdc, "MENU", rc(si(24), si(82), side-si(40), si(16)), colMuted, hFontSub, dtSingle)
	// top bar: breadcrumb + page title on the left, actions + avatar right
	fillRc(hdc, rc(side, 0, w-side, hdrH), brCard)
	fillRc(hdc, rc(side, hdrH-si(1), w-side, si(1)), brBorder)
	page, crumb := "Dashboard", "Home / Dashboard"
	if curTab == 1 {
		page, crumb = "Engine log", "Home / Engine log"
	}
	txt(hdc, crumb, rc(side+si(24), si(10), si(240), si(16)), colSub, hFontSub, dtSingle|dtEllip)
	txt(hdc, page, rc(side+si(24), si(26), si(200), si(26)), colText, hFontTitle, dtSingle|dtVCent)
	// status badge beside the title: dot + tinted pill
	st, fg, bg := "", colSub, brTrack
	switch s.phase {
	case "ready":
		st, fg, bg = "ready :"+fmt.Sprint(s.port), colOk, brOk50
		if s.model != "" {
			st += "  ·  " + shortModel(s.model)
		}
		st += fmt.Sprintf("  ·  %d ms", s.lat)
		if !s.managed {
			st += "  (external)"
		}
	case "loading":
		st, fg, bg = "loading model on :"+fmt.Sprint(s.port), colWarn, brWarn50
	default:
		st = "engine stopped"
		if s.exitMsg != "" {
			st += "   " + s.exitMsg
		}
	}
	pr := rc(side+si(232), si(22), si(340), si(24))
	// clamp so the pill ends before the header buttons (444px with the avatar)
	if lim := w - si(410) - pr.l; pr.r-pr.l > lim {
		pr.r = pr.l + max32(si(60), lim)
	}
	pill(hdc, pr, bg)
	d := si(7)
	fillEllipse(hdc, rc(pr.l+si(11), pr.t+(pr.b-pr.t-d)/2, d, d), brushOf(fg))
	txt(hdc, st, rc(pr.l+si(11)+d+si(6), pr.t, pr.r-pr.l-si(23)-d-si(12), pr.b-pr.t), fg, hFontSub, dtSingle|dtVCent|dtEllip)
	av := rc(w-si(24)-si(32), si(16), si(32), si(32))
	fillEllipse(hdc, av, brAcc50)
	txt(hdc, "G", av, colAccent, hFontBold, dtSingle|dtVCent|dtCenter)
	hdr, tabs := layoutMain(w, h)
	for _, b := range tabs {
		drawBtn(hdc, b, b.id == idTabM+curTab, s.up)
	}
	for _, b := range hdr {
		if b.id == idClearFilter && !clearVisible() {
			continue
		}
		drawBtn(hdc, b, false, s.up)
	}
	// engine card pinned to the bottom of the sidebar
	if h-si(160) > si(330) {
		ec := rc(si(16), h-si(136), side-si(32), si(120))
		card(hdc, ec, si(12))
		txt(hdc, "ENGINE", rc(ec.l+si(14), ec.t+si(12), ec.r-ec.l-si(28), si(16)), colMuted, hFontSub, dtSingle)
		ph, pcol := "stopped", colMuted
		if s.up {
			ph, pcol = "serving", colOk
		} else if s.managed {
			ph, pcol = "loading", colWarn
		}
		d := si(7)
		fillEllipse(hdc, rc(ec.l+si(14), ec.t+si(40), d, d), brushOf(pcol))
		txt(hdc, ph, rc(ec.l+si(14)+d+si(8), ec.t+si(34), ec.r-ec.l-si(40), si(18)), pcol, hFontBold, dtSingle|dtVCent)
		line := "no engine process"
		switch {
		case s.managed:
			line = fmt.Sprintf("pid %d  ·  :%d", s.pid, s.port)
		case s.up:
			line = fmt.Sprintf("external  ·  :%d", s.port)
		}
		txt(hdc, line, rc(ec.l+si(14), ec.t+si(58), ec.r-ec.l-si(28), si(16)), colSub, hFontSub, dtSingle|dtEllip)
		hint := "Launch to start"
		if s.up && s.model != "" {
			hint = shortModel(s.model)
		} else if s.managed && s.sinceSec > 0 {
			hint = "up " + fmtDur(s.sinceSec)
		}
		txt(hdc, hint, rc(ec.l+si(14), ec.t+si(78), ec.r-ec.l-si(28), si(16)), colMuted, hFontSub, dtSingle|dtEllip)
	}
	cards := []struct {
		t, b, sub string
		frac      float64
		his       []float64
	}{
		{"CPU", fmt.Sprintf("%.0f%%", s.cpu), "all cores", s.cpu / 100, cpu},
		{"Memory", fmtGB(s.ramUsed), fmt.Sprintf("of %s", fmtGB(s.ramTot)), s.ramUsed / maxF(s.ramTot, 1), ram},
		{"GPU", fmt.Sprintf("%.0f%%", s.gpu), fmt.Sprintf("%.1f / %.1f GB", s.gpuGB, s.gpuTot), s.gpu / 100, gpu},
		{"Generating", fmt.Sprintf("%.1f", s.genTps), fmt.Sprintf("tok/s  ·  read %.0f", s.preTps), s.genTps / 100, gen},
		{"Engine RAM", "off", "engine stopped", 0, eng},
	}
	if s.engKnown {
		cards[4].b = fmtGB(s.engGB)
		cards[4].sub = fmt.Sprintf("pid %d  ·  %dk tokens out", s.pid, s.genTok/1000)
		cards[4].frac = s.engGB / maxF(s.ramTot, 1)
	}
	for i, c := range cards {
		drawCard(hdc, cl.cards[i], c.t, c.b, c.sub, c.frac, c.his)
	}
	if len(s.disks) > 0 {
		dw := (w - side - si(48)) / int32(len(s.disks))
		for i, dk := range s.disks {
			x := side + si(24) + int32(i)*dw
			used := maxF(dk.tot-dk.free, 0) / maxF(dk.tot, 1)
			txt(hdc, fmt.Sprintf("%s   %s free of %s", dk.name, fmtGB(dk.free), fmtGB(dk.tot)),
				rc(x, cl.diskY+si(2), dw-si(16), si(16)), colSub, hFontSub, dtSingle|dtEllip)
			pill(hdc, rc(x, cl.diskY+si(22), dw-si(16), si(6)), brTrack)
			if used > 0.01 {
				pill(hdc, rc(x, cl.diskY+si(22), int32(float64(dw-si(16))*used), si(6)), brAccent)
			}
		}
	}
	b := bodyRect(w, h)
	card(hdc, b, si(20))
	if curTab == 0 {
		title := "Models"
		if len(shown) != total {
			title = fmt.Sprintf("Models  (%d of %d)", len(shown), total)
		}
		txt(hdc, title, rc(b.l+si(16), b.t, si(300), si(48)), colText, hFontBold, dtSingle|dtVCent|dtEllip)
	} else {
		txt(hdc, "Engine log", rc(b.l+si(16), b.t, si(100), si(48)), colText, hFontBold, dtSingle|dtVCent|dtEllip)
		txt(hdc, "stdout / stderr", rc(b.l+si(110), b.t+si(14), si(150), si(18)), colMuted, hFontSub, dtSingle)
	}
	fillRc(hdc, rc(side, h-sbh, w-side, sbh), brBg)
	fillRc(hdc, rc(side, h-sbh, w-side, 1), brBorder)
	left := info
	if curTab == 1 {
		left = "engine stdout/stderr"
	}
	txt(hdc, left, rc(side+si(16), h-sbh, (w-side)/2-si(24), sbh), colSub, hFontSub, dtSingle|dtVCent|dtEllip)
	right := ""
	if selM != nil {
		right = selM.Name
		if c := effCtx(*selM); c != "" {
			right += "  ·  ctx " + c
		}
		right += "   " + selM.Path
	}
	if s.managed && s.sinceSec > 0 {
		right = "engine up " + fmtDur(s.sinceSec) + "   " + right
	}
	txt(hdc, right, rc(side+(w-side)/2, h-sbh, (w-side)/2-si(16), sbh), colSub, hFontSub, dtSingle|dtVCent|dtRight|dtEllip)
}

// ---------- dialogs ----------
const (
	dLaunchAct = iota + 10
	dCancel
	dBrModel
	dBrMtp
	dBrVis
	dSave
	dCancel2
	dBrEng
	dBrRock
	dTplSave
	dTplDel
	dMSSave
	dCancel3
)

type dlgT struct {
	hwnd  uintptr
	btns  []btn
	ed    map[string]uintptr
	cb    map[string]uintptr
	cbopt map[string][]string
	m     Model                // set for the model settings dialog
	paint func(uintptr, *dlgT) // parent-owned background decoration
}

var dlgLaunch, dlgSet, dlgModel *dlgT

func mkDlg(class, title string, w, h int32, proc uintptr) uintptr {
	var pr rect
	if hwndMain != 0 {
		pGetWinRc.Call(hwndMain, uintptr(unsafe.Pointer(&pr)))
	}
	x, y := uintptr((smx(0)-si(w))/2), uintptr((smx(1)-si(h))/2)
	if pr.r > pr.l {
		x = uintptr(pr.l) + (uintptr(pr.r-pr.l)-uintptr(si(w)))/2
		y = uintptr(pr.t) + (uintptr(pr.b-pr.t)-uintptr(si(h)))/2
	}
	r, _, _ := pCreateWin.Call(0x00000001, uintptr(unsafe.Pointer(ptr(class))), uintptr(unsafe.Pointer(ptr(title))),
		wsPopup|wsCaption|wsSysMenu, x, y, uintptr(si(w)), uintptr(si(h)), hwndMain, 0, hInst, 0)
	_ = proc
	return r
}
func lbl(text string, x, y, w int32, parent uintptr) uintptr {
	h := createChild("STATIC", text, wsChild|wsVisible, si(x), si(y), si(w), si(20), parent)
	pSendMsg.Call(h, wmSetFont, hFont, 1)
	return h
}
func section(text string, x, y, w int32, parent uintptr) uintptr {
	h := createChild("STATIC", text, wsChild|wsVisible, si(x), si(y), si(w), si(18), parent)
	pSendMsg.Call(h, wmSetFont, hFontBold, 1)
	return h
}
func hint(text string, x, y, w int32, parent uintptr) uintptr {
	h := createChild("STATIC", text, wsChild|wsVisible, si(x), si(y), si(w), si(16), parent)
	pSendMsg.Call(h, wmSetFont, hFontSub, 1)
	return h
}
func titleLbl(text string, x, y, w int32, parent uintptr) uintptr {
	h := createChild("STATIC", text, wsChild|wsVisible, si(x), si(y), si(w), si(28), parent)
	pSendMsg.Call(h, wmSetFont, hFontTitle, 1)
	return h
}
func edt(val string, x, y, w, h int32, parent uintptr, multi bool) uintptr {
	st := uintptr(wsChild | wsVisible | wsBorder | esAutoV | wsTabStop)
	if multi {
		st |= esMulti | wsVScroll
	}
	hw := createChild("EDIT", val, st, si(x), si(y), si(w), si(h), parent)
	pSendMsg.Call(hw, wmSetFont, hFont, 1)
	return hw
}
func combo(x, y, w int32, parent uintptr) uintptr {
	h := createChild("COMBOBOX", "", wsChild|wsVisible|cbsDropL|wsVScroll|wsTabStop, si(x), si(y), si(w), si(200), parent)
	pSendMsg.Call(h, wmSetFont, hFont, 1)
	return h
}
func cbFill(h uintptr, items []string, sel string) {
	idx := 0
	for i, it := range items {
		pSendMsg.Call(h, cbAddStr, 0, uintptr(unsafe.Pointer(ptr(it))))
		if it == sel {
			idx = i
		}
	}
	pSendMsg.Call(h, cbSetCur, uintptr(idx), 0)
}
func cbVal(h uintptr, items []string) string {
	r, _, _ := pSendMsg.Call(h, cbGetSel, 0, 0)
	i := int(int32(r))
	if i < 0 || i >= len(items) {
		return ""
	}
	return items[i]
}

var (
	thinkOpts = []string{"on", "off", "auto"}
	effOpts   = []string{"auto", "minimal", "low", "medium", "high", "xhigh", "max"}
	specLbls  = []string{"(engine default)", "off", "mtp", "dflash2", "dspark"}
	specVals  = []string{"", "off", "mtp", "dflash2", "dspark"}
	hostOpts  = []string{"0.0.0.0", "127.0.0.1"}
	polLbls   = []string{"(engine default)", "length", "survival"}
	polVals   = []string{"", "length", "survival"}
)

// launchForm merges defaults, saved settings and the selected model into the launch form.
func launchForm() map[string]string {
	form := map[string]string{}
	for _, f := range flagFields {
		if f.Def != "" {
			form[f.ID] = f.Def
		}
	}
	setMu.Lock()
	for k, v := range sett.LastForm {
		if v != "" {
			form[k] = v
		}
	}
	setMu.Unlock()
	uiMu.Lock()
	if selIdx >= 0 && selIdx < len(uiModels) {
		m := uiModels[selIdx]
		form["model"] = m.Path
		if m.Served != "" {
			form["servedName"] = m.Served
		}
		form["mmproj"] = m.Vision
		if m.Mtp != "" {
			form["mtpModel"] = m.Mtp
			form["speculative"] = "mtp"
		}
		if o := ctxOverride(m.Path); o == "0" {
			if m.Ctx > 0 {
				form["context"] = fmt.Sprintf("%d", m.Ctx)
			} else {
				form["context"] = "0" // GGUF has no context_length; 0 = engine native
			}
		} else if o != "" {
			form["context"] = o
		} else if m.Ctx > 0 {
			setMu.Lock()
			c := sett.LastForm["context"]
			setMu.Unlock()
			if c == "" || c == "131072" {
				form["context"] = fmt.Sprintf("%d", m.Ctx)
			}
		}
	}
	uiMu.Unlock()
	return form
}
func saveLaunchForm() {
	setMu.Lock()
	sett.LastForm = readLaunchForm()
	setMu.Unlock()
	saveSettings()
	doLaunch(readLaunchForm())
}
func openLaunch() {
	if dlgLaunch != nil {
		return
	}
	form := launchForm()
	dlgLaunch = &dlgT{ed: map[string]uintptr{}, cb: map[string]uintptr{}}
	d := dlgLaunch
	d.hwnd = mkDlg("gufoDeskLaunch", "Launch engine", 720, 700, 0)
	d.paint = func(hdc uintptr, d *dlgT) {
		panel(hdc, rc(si(20), si(66), si(680), si(104)), si(16), brBorder, brCard)
		panel(hdc, rc(si(20), si(180), si(680), si(100)), si(16), brBorder, brCard)
		panel(hdc, rc(si(20), si(290), si(680), si(132)), si(16), brBorder, brCard)
		panel(hdc, rc(si(20), si(432), si(680), si(164)), si(16), brBorder, brCard)
	}
	g := func(k string) string {
		v := form[k]
		if k == "speculative" && v == "" {
			return "(engine default)"
		}
		if k == "mtpPolicy" && v == "" {
			return "(engine default)"
		}
		if k == "think" && v == "" {
			return "on"
		}
		if k == "reasoningEffort" && v == "" {
			return "auto"
		}
		return v
	}
	titleLbl("Start a model server", 24, 12, 500, d.hwnd)
	hint("Select a GGUF model and tune the server before starting.", 24, 42, 650, d.hwnd)
	section("Model", 36, 78, 120, d.hwnd)
	lbl("Model (.gguf)", 36, 106, 120, d.hwnd)
	d.ed["model"] = edt(g("model"), 156, 104, 470, 26, d.hwnd, false)
	lbl("Served model name", 36, 138, 120, d.hwnd)
	d.ed["servedName"] = edt(g("servedName"), 156, 136, 470, 26, d.hwnd, false)
	section("Server", 36, 192, 120, d.hwnd)
	lbl("Port", 36, 222, 80, d.hwnd)
	d.ed["port"] = edt(g("port"), 156, 220, 100, 26, d.hwnd, false)
	lbl("Context", 300, 222, 80, d.hwnd)
	d.ed["context"] = edt(g("context"), 380, 220, 110, 26, d.hwnd, false)
	lbl("Sessions", 36, 250, 80, d.hwnd)
	d.ed["sessions"] = edt(g("sessions"), 156, 248, 100, 26, d.hwnd, false)
	lbl("Bind host", 300, 250, 80, d.hwnd)
	d.cb["host"] = combo(380, 248, 110, d.hwnd)
	cbFill(d.cb["host"], hostOpts, g("host"))
	section("Generation", 36, 302, 120, d.hwnd)
	lbl("Think", 36, 332, 80, d.hwnd)
	d.cb["think"] = combo(156, 330, 140, d.hwnd)
	cbFill(d.cb["think"], thinkOpts, g("think"))
	lbl("Reasoning effort", 330, 332, 110, d.hwnd)
	d.cb["reasoningEffort"] = combo(440, 330, 160, d.hwnd)
	cbFill(d.cb["reasoningEffort"], effOpts, g("reasoningEffort"))
	lbl("Speculative", 36, 360, 100, d.hwnd)
	d.cb["speculative"] = combo(156, 358, 140, d.hwnd)
	cbFill(d.cb["speculative"], specLbls, g("speculative"))
	lbl("MTP model (draft)", 330, 360, 110, d.hwnd)
	d.ed["mtpModel"] = edt(g("mtpModel"), 440, 358, 160, 26, d.hwnd, false)
	lbl("Vision (mmproj)", 36, 388, 110, d.hwnd)
	d.ed["mmproj"] = edt(g("mmproj"), 156, 386, 470, 26, d.hwnd, false)
	section("Advanced", 36, 444, 120, d.hwnd)
	lbl("Draft tokens", 36, 474, 100, d.hwnd)
	d.ed["draftTokens"] = edt(g("draftTokens"), 156, 472, 100, 26, d.hwnd, false)
	lbl("MTP policy", 300, 474, 90, d.hwnd)
	d.cb["mtpPolicy"] = combo(390, 472, 110, d.hwnd)
	cbFill(d.cb["mtpPolicy"], polLbls, g("mtpPolicy"))
	lbl("Extra flags - appended verbatim, e.g. --temperature 0.7 --top-p 0.8", 36, 502, 500, d.hwnd)
	d.ed["extra"] = edt(g("extra"), 36, 522, 640, 52, d.hwnd, true)
	hint("Engine defaults apply unless you set a value.", 36, 580, 500, d.hwnd)
	section("Templates", 20, 604, 70, d.hwnd)
	d.cb["tpl"] = createChild("COMBOBOX", "", wsChild|wsVisible|0x0002|wsVScroll|wsTabStop, si(100), si(600), si(220), si(26), d.hwnd)
	pSendMsg.Call(d.cb["tpl"], wmSetFont, hFont, 1)
	refillTpl(d)
	d.btns = []btn{
		{drc(610, 632, 100, 30), dLaunchAct, "Launch", 1},
		{drc(520, 632, 86, 30), dCancel, "Cancel", 0},
		{drc(632, 104, 44, 26), dBrModel, "...", 0},
		{drc(608, 358, 44, 26), dBrMtp, "...", 0},
		{drc(632, 386, 44, 26), dBrVis, "...", 0},
		{drc(330, 600, 70, 26), dTplSave, "Save", 0},
		{drc(408, 600, 70, 26), dTplDel, "Delete", 0},
	}
	pEnableWin.Call(hwndMain, 0)
	pShowWin.Call(d.hwnd, swShow)
}
func closeLaunch() {
	if dlgLaunch == nil {
		return
	}
	h := dlgLaunch.hwnd
	dlgLaunch = nil
	pEnableWin.Call(hwndMain, 1)
	pDestroyWin.Call(h)
	pSetFocus.Call(hwndMain)
}
func refillTpl(d *dlgT) {
	pSendMsg.Call(d.cb["tpl"], cbReset, 0, 0)
	setMu.Lock()
	names := make([]string, 0, len(sett.Templates))
	for n := range sett.Templates {
		names = append(names, n)
	}
	setMu.Unlock()
	sort.Strings(names)
	for _, n := range names {
		pSendMsg.Call(d.cb["tpl"], cbAddStr, 0, uintptr(unsafe.Pointer(ptr(n))))
	}
}
func tplSave() {
	d := dlgLaunch
	name := strings.TrimSpace(getT(d.cb["tpl"]))
	if name == "" {
		return
	}
	setMu.Lock()
	if sett.Templates == nil {
		sett.Templates = map[string]map[string]string{}
	}
	sett.Templates[name] = readLaunchForm()
	setMu.Unlock()
	saveSettings()
	refillTpl(d)
	setT(d.cb["tpl"], name)
}
func tplDel() {
	d := dlgLaunch
	name := strings.TrimSpace(getT(d.cb["tpl"]))
	if name == "" {
		return
	}
	setMu.Lock()
	delete(sett.Templates, name)
	setMu.Unlock()
	saveSettings()
	refillTpl(d)
	setT(d.cb["tpl"], "")
}
func applyTemplate(name string) {
	setMu.Lock()
	form := sett.Templates[name]
	setMu.Unlock()
	if form == nil {
		return
	}
	d := dlgLaunch
	setT(d.ed["model"], form["model"])
	setT(d.ed["servedName"], form["servedName"])
	setT(d.ed["port"], form["port"])
	setT(d.ed["context"], form["context"])
	setT(d.ed["mtpModel"], form["mtpModel"])
	setT(d.ed["mmproj"], form["mmproj"])
	setT(d.ed["sessions"], form["sessions"])
	setT(d.ed["draftTokens"], form["draftTokens"])
	setT(d.ed["extra"], form["extra"])
	for k, items := range map[string][]string{"think": thinkOpts, "reasoningEffort": effOpts, "host": hostOpts} {
		cbFill(d.cb[k], items, form[k])
	}
	for k, lbls := range map[string][]string{"speculative": specLbls, "mtpPolicy": polLbls} {
		vals := specVals
		if k == "mtpPolicy" {
			vals = polVals
		}
		sel := 0
		for i, v := range vals {
			if v == form[k] {
				sel = i
			}
		}
		if sel >= len(lbls) {
			sel = 0
		}
		pSendMsg.Call(d.cb[k], cbSetCur, uintptr(sel), 0)
	}
}
func readLaunchForm() map[string]string {
	d := dlgLaunch
	specSel := cbSelIdx(d.cb["speculative"])
	if specSel < 0 || specSel >= len(specVals) {
		specSel = 0
	}
	polSel := cbSelIdx(d.cb["mtpPolicy"])
	if polSel < 0 || polSel >= len(polVals) {
		polSel = 0
	}
	f := map[string]string{
		"model":           getT(d.ed["model"]),
		"servedName":      getT(d.ed["servedName"]),
		"port":            getT(d.ed["port"]),
		"context":         getT(d.ed["context"]),
		"think":           cbVal(d.cb["think"], thinkOpts),
		"reasoningEffort": cbVal(d.cb["reasoningEffort"], effOpts),
		"speculative":     specVals[specSel],
		"mtpModel":        getT(d.ed["mtpModel"]),
		"mmproj":          getT(d.ed["mmproj"]),
		"host":            cbVal(d.cb["host"], hostOpts),
		"sessions":        getT(d.ed["sessions"]),
		"draftTokens":     getT(d.ed["draftTokens"]),
		"mtpPolicy":       polVals[polSel],
		"extra":           getT(d.ed["extra"]),
	}
	return f
}
func cbSelIdx(h uintptr) int {
	r, _, _ := pSendMsg.Call(h, cbGetSel, 0, 0)
	return int(int32(r))
}
func clickLaunch(lp uintptr) {
	if dlgLaunch == nil {
		return
	}
	x := int32(int16(uint16(lp)))
	y := int32(int16(uint16(lp >> 16)))
	d := dlgLaunch
	for _, b := range d.btns {
		if !inBtn(b, x, y) {
			continue
		}
		switch b.id {
		case dLaunchAct:
			saveLaunchForm()
		case dCancel:
			closeLaunch()
		case dBrModel:
			if f := browseFile(d.hwnd, getT(d.ed["model"])); f != "" {
				setT(d.ed["model"], f)
			}
		case dBrMtp:
			if f := browseFile(d.hwnd, getT(d.ed["mtpModel"])); f != "" {
				setT(d.ed["mtpModel"], f)
			}
		case dBrVis:
			if f := browseFile(d.hwnd, getT(d.ed["mmproj"])); f != "" {
				setT(d.ed["mmproj"], f)
			}
		case dTplSave:
			tplSave()
		case dTplDel:
			tplDel()
		}
		return
	}
}
func paintDlg(hwnd uintptr, d *dlgT) uintptr {
	var ps paintps
	hdc, _, _ := pBeginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
	var r rect
	pGetCliRc.Call(hwnd, uintptr(unsafe.Pointer(&r)))
	mem, _, _ := pCompDC.Call(hdc)
	bmp, _, _ := pCompBmp.Call(hdc, uintptr(r.r), uintptr(r.b))
	old, _, _ := pSelectObj.Call(mem, bmp)
	fillRc(mem, rc(0, 0, r.r, r.b), brBg)
	if d != nil {
		if d.paint != nil {
			d.paint(mem, d)
		}
		for _, b := range d.btns {
			drawBtn(mem, b, false, false)
		}
	}
	pBitBlt.Call(hdc, 0, 0, uintptr(r.r), uintptr(r.b), mem, 0, 0, 0xCC0020)
	pSelectObj.Call(mem, old)
	pDeleteObj.Call(bmp)
	pDeleteDC.Call(mem)
	pEndPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
	return 0
}
func wndLaunch(hwnd, m, wp, lp uintptr) uintptr {
	switch m {
	case wmPaint:
		return paintDlg(hwnd, dlgLaunch)
	case wmErase:
		return 1
	case wmCommand:
		if dlgLaunch != nil && lp == dlgLaunch.cb["tpl"] && wp>>16 == 1 {
			applyTemplate(strings.TrimSpace(getT(dlgLaunch.cb["tpl"])))
			return 0
		}
		if lp == dlgLaunch.ed["extra"] && wp>>16 == 0x300 {
			return 0
		}
		switch int(wp & 0xffff) {
		case 1:
			saveLaunchForm()
		case 2:
			closeLaunch()
		}
		return 0
	case wmKeyDown:
		if wp == 13 {
			if lp != dlgLaunch.ed["extra"] {
				saveLaunchForm()
			}
			return 0
		}
		if wp == 27 {
			closeLaunch()
			return 0
		}
		return 0
	case wmClose:
		closeLaunch()
		return 0
	case wmLDown:
		clickLaunch(lp)
		pInvalid.Call(hwnd, 0, 0)
		return 0
	case wmCtlSt:
		return ctlColor(wp, false)
	case wmCtlEd, wmCtlLb:
		return ctlColor(wp, true)
	}
	r, _, _ := pDefProc.Call(hwnd, m, wp, lp)
	return r
}

// ---------- settings dialog ----------
func openSettings() {
	if dlgSet != nil {
		return
	}
	setMu.Lock()
	eng, rock := sett.EnginePath, sett.RockPath
	dirs := strings.Join(sett.ExtraDirs, "\r\n")
	setMu.Unlock()
	dlgSet = &dlgT{ed: map[string]uintptr{}}
	d := dlgSet
	d.hwnd = mkDlg("gufoDeskSet", "Settings", 720, 420, 0)
	d.paint = func(hdc uintptr, d *dlgT) {
		panel(hdc, rc(si(20), si(76), si(680), si(96)), si(16), brBorder, brCard)
		panel(hdc, rc(si(20), si(182), si(680), si(132)), si(16), brBorder, brCard)
	}
	titleLbl("Settings", 24, 12, 500, d.hwnd)
	hint("Configure engine paths and model locations.", 24, 42, 650, d.hwnd)
	section("Engine", 36, 88, 120, d.hwnd)
	lbl("Engine (gufo.exe)", 36, 118, 120, d.hwnd)
	d.ed["engine"] = edt(eng, 156, 116, 480, 26, d.hwnd, false)
	lbl("TheRock bin dir", 36, 150, 120, d.hwnd)
	d.ed["rock"] = edt(rock, 156, 148, 480, 26, d.hwnd, false)
	section("Model folders", 36, 194, 160, d.hwnd)
	hint("One directory per line; subdirectories are scanned for .gguf files.", 36, 222, 500, d.hwnd)
	d.ed["dirs"] = edt(dirs, 36, 246, 640, 48, d.hwnd, true)
	hint("Paths are saved locally on this machine.", 36, 296, 500, d.hwnd)
	d.btns = []btn{
		{drc(610, 320, 100, 30), dSave, "Save", 1},
		{drc(520, 320, 86, 30), dCancel2, "Cancel", 0},
		{drc(644, 116, 44, 26), dBrEng, "...", 0},
		{drc(644, 148, 44, 26), dBrRock, "...", 0},
	}
	pEnableWin.Call(hwndMain, 0)
	pShowWin.Call(d.hwnd, swShow)
}
func closeSet() {
	if dlgSet == nil {
		return
	}
	h := dlgSet.hwnd
	dlgSet = nil
	pEnableWin.Call(hwndMain, 1)
	pDestroyWin.Call(h)
	pSetFocus.Call(hwndMain)
}
func clickSet(lp uintptr) {
	if dlgSet == nil {
		return
	}
	x := int32(int16(uint16(lp)))
	y := int32(int16(uint16(lp >> 16)))
	d := dlgSet
	for _, b := range d.btns {
		if !inBtn(b, x, y) {
			continue
		}
		switch b.id {
		case dSave:
			doSave()
		case dCancel2:
			closeSet()
		case dBrEng:
			if f := browseFile(d.hwnd, getT(d.ed["engine"])); f != "" {
				setT(d.ed["engine"], f)
			}
		case dBrRock:
			if f := browseDir(d.hwnd, getT(d.ed["rock"])); f != "" {
				setT(d.ed["rock"], f)
			}
		}
		return
	}
}
func wndSet(hwnd, m, wp, lp uintptr) uintptr {
	switch m {
	case wmPaint:
		return paintDlg(hwnd, dlgSet)
	case wmErase:
		return 1
	case wmCommand:
		switch int(wp & 0xffff) {
		case 1:
			doSave()
		case 2:
			closeSet()
		}
		return 0
	case wmKeyDown:
		if wp == 13 {
			if lp != dlgSet.ed["dirs"] {
				doSave()
			}
			return 0
		}
		if wp == 27 {
			closeSet()
			return 0
		}
		return 0
	case wmClose:
		closeSet()
		return 0
	case wmLDown:
		clickSet(lp)
		pInvalid.Call(hwnd, 0, 0)
		return 0
	case wmCtlSt:
		return ctlColor(wp, false)
	case wmCtlEd, wmCtlLb:
		return ctlColor(wp, true)
	}
	r, _, _ := pDefProc.Call(hwnd, m, wp, lp)
	return r
}

// ---------- model settings dialog ----------
// openModelSet edits the per-model context override for the selected model.
func openModelSet() {
	if dlgModel != nil {
		return
	}
	uiMu.Lock()
	if selIdx < 0 || selIdx >= len(uiModels) {
		uiMu.Unlock()
		alert("Select a model in the table first.")
		return
	}
	m := uiModels[selIdx]
	uiMu.Unlock()
	dlgModel = &dlgT{ed: map[string]uintptr{}, m: m}
	d := dlgModel
	d.hwnd = mkDlg("gufoDeskModel", "Model settings", 620, 280, 0)
	d.paint = func(hdc uintptr, d *dlgT) {
		panel(hdc, rc(si(20), si(76), si(580), si(116)), si(16), brBorder, brCard)
	}
	titleLbl(m.Name, 24, 12, 560, d.hwnd)
	hint("Override the context window for this model.", 24, 42, 540, d.hwnd)
	nat := "has no native context stored"
	if m.Ctx > 0 {
		nat = "native context " + fmtCtx(m.Ctx)
	}
	hint("Model "+nat+". An override wins over it and over the default Context field.", 36, 88, 540, d.hwnd)
	hint("Leave empty to use engine defaults. Enter 0 or native to use the GGUF value.", 36, 112, 540, d.hwnd)
	lbl("Context override", 36, 160, 120, d.hwnd)
	d.ed["ctx"] = edt(ctxOverride(m.Path), 160, 158, 180, 26, d.hwnd, false)
	d.btns = []btn{
		{drc(510, 210, 100, 30), dMSSave, "Save", 1},
		{drc(420, 210, 86, 30), dCancel3, "Cancel", 0},
	}
	pEnableWin.Call(hwndMain, 0)
	pShowWin.Call(d.hwnd, swShow)
}
func closeModelSet() {
	if dlgModel == nil {
		return
	}
	h := dlgModel.hwnd
	dlgModel = nil
	pEnableWin.Call(hwndMain, 1)
	pDestroyWin.Call(h)
	pSetFocus.Call(hwndMain)
}
func clickModel(lp uintptr) {
	if dlgModel == nil {
		return
	}
	x := int32(int16(uint16(lp)))
	y := int32(int16(uint16(lp >> 16)))
	for _, b := range dlgModel.btns {
		if !inBtn(b, x, y) {
			continue
		}
		switch b.id {
		case dMSSave:
			doMSave()
		case dCancel3:
			closeModelSet()
		}
		return
	}
}
func doMSave() {
	d := dlgModel
	if d == nil {
		return
	}
	v := strings.ToLower(strings.TrimSpace(getT(d.ed["ctx"])))
	if v == "native" {
		v = "0"
	}
	if v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil || n < 0 {
			alert("Context must be 0/native or a positive number of tokens.")
			return
		}
		v = strconv.FormatInt(n, 10)
	}
	setCtxOverride(d.m.Path, v)
	saveSettings()
	closeModelSet()
	fillList()
}
func wndModel(hwnd, m, wp, lp uintptr) uintptr {
	switch m {
	case wmPaint:
		return paintDlg(hwnd, dlgModel)
	case wmErase:
		return 1
	case wmCommand:
		switch int(wp & 0xffff) {
		case 1:
			doMSave()
		case 2:
			closeModelSet()
		}
		return 0
	case wmKeyDown:
		if wp == 13 {
			doMSave()
			return 0
		}
		if wp == 27 {
			closeModelSet()
			return 0
		}
		return 0
	case wmClose:
		closeModelSet()
		return 0
	case wmLDown:
		clickModel(lp)
		pInvalid.Call(hwnd, 0, 0)
		return 0
	case wmCtlSt:
		return ctlColor(wp, false)
	case wmCtlEd, wmCtlLb:
		return ctlColor(wp, true)
	}
	r, _, _ := pDefProc.Call(hwnd, m, wp, lp)
	return r
}

// ---------- file open ----------
type ofnT struct {
	size      uint32
	_         uint32
	owner     uintptr
	inst      uintptr
	filter    *uint16
	custom    *uint16
	maxCust   uint32
	fIdx      uint32
	file      *uint16
	maxFile   uint32
	_2        uint32
	fileTitle *uint16
	maxTitle  uint32
	_3        uint32
	dir       *uint16
	title     *uint16
	flags     uint32
	off       uint16
	ext       uint16
	defExt    *uint16
	lCust     uintptr
	hook      uintptr
	tplName   *uint16
	reserved  uintptr
	dwRes     uint32
	flagsEx   uint32
}

func browseFile(owner uintptr, cur string) string {
	buf := make([]uint16, 1024)
	f := utf16.Encode([]rune("GGUF models\x00*.gguf\x00All files\x00*.*\x00\x00"))
	o := ofnT{
		owner: owner, inst: hInst,
		filter: &f[0], file: &buf[0], maxFile: 1024,
		flags: 0x00080000 | 0x1000 | 0x800 | 4 | 8, // OFN_EXPLORER|FILEMUSTEXIST|PATHMUSTEXIST|HIDEREADONLY|NOCHANGEDIR
	}
	o.size = uint32(unsafe.Sizeof(o))
	if i := strings.LastIndexAny(cur, `\/`); i > 2 { // start in the folder already typed in the field
		o.dir = ptr(cur[:i])
	}
	if o.size != 152 { // OPENFILENAMEW is 152 bytes on x64; a wrong size makes commdlg misread the struct
		panic("ofnT layout drifted")
	}
	r, _, _ := pGetOpen.Call(uintptr(unsafe.Pointer(&o)))
	if r == 0 {
		return ""
	}
	return syscall.UTF16ToString(buf)
}

type browseInfo struct {
	owner uintptr
	pidl  uintptr
	name  *uint16
	title *uint16
	flags uint32
	lpfn  uintptr
	param uintptr
	image int32
}

// browseDir picks a folder (the file dialog cannot); cur is the current
// setting, shown as the starting location.
func browseDir(owner uintptr, cur string) string {
	disp := make([]uint16, 260)
	bi := browseInfo{owner: owner, name: &disp[0], title: ptr("Select folder"), flags: 0x1 | 0x40} // BIF_RETURNONLYFSDIRS|BIF_NEWDIALOGSTYLE
	if cur != "" {
		var pidl uintptr
		if p, err := syscall.UTF16PtrFromString(cur); err == nil {
			if r, _, _ := pParseName.Call(uintptr(unsafe.Pointer(p)), 0,
				uintptr(unsafe.Pointer(&pidl)), 0); r == 0 && pidl != 0 {
				bi.pidl = pidl
				defer pTaskFree.Call(pidl)
			}
		}
	}
	pidl, _, _ := pBrowseDir.Call(uintptr(unsafe.Pointer(&bi)))
	if pidl == 0 {
		return ""
	}
	defer pTaskFree.Call(pidl)
	out := make([]uint16, 260)
	if r, _, _ := pPathFromID.Call(pidl, uintptr(unsafe.Pointer(&out[0]))); r == 0 {
		return ""
	}
	return syscall.UTF16ToString(out)
}

// ---------- bootstrap ----------
func lvHeader() uintptr {
	if listH == 0 {
		return 0
	}
	h, _, _ := pSendMsg.Call(listH, 0x1017, 0, 0)
	return h
}
func allBtns() []btn {
	var r rect
	pGetCliRc.Call(hwndMain, uintptr(unsafe.Pointer(&r)))
	hdr, tabs := layoutMain(r.r, r.b)
	out := make([]btn, 0, len(hdr)+len(tabs))
	for _, b := range hdr {
		if b.id == idClearFilter && !clearVisible() {
			continue
		}
		out = append(out, b)
	}
	return append(out, tabs...)
}
func hotset(id int) {
	if id != hotID {
		hotID = id
		pInvalid.Call(hwndMain, 0, 0)
	}
}
func hoverMain(lp uintptr) {
	x := int32(int16(uint16(lp)))
	y := int32(int16(uint16(lp >> 16)))
	id := 0
	bs := allBtns()
	for _, b := range bs {
		if inBtn(b, x, y) {
			id = b.id
			break
		}
	}
	hotset(id)
	var tm struct {
		cb, fl uint32
		hnd    uintptr
		ht     uint32
	}
	tm.cb = uint32(unsafe.Sizeof(tm))
	tm.fl = tmeLeave
	tm.hnd = hwndMain
	pTrack.Call(uintptr(unsafe.Pointer(&tm)))
}

// overBtnCursor shows the hand cursor over custom (owner-painted) buttons.
func overBtnCursor() bool {
	var pt point
	if r, _, _ := pGetCurP.Call(uintptr(unsafe.Pointer(&pt))); r == 0 {
		return false
	}
	pS2C.Call(hwndMain, uintptr(unsafe.Pointer(&pt)))
	for _, b := range allBtns() {
		if inBtn(b, pt.x, pt.y) {
			hotset(b.id)
			c, _, _ := pLoadCursor.Call(0, 32513)
			if c != 0 {
				pSetCur.Call(c)
			}
			return true
		}
	}
	return false
}
func extrasOf(m Model) string {
	var ex []string
	if m.Shards > 1 {
		ex = append(ex, fmt.Sprintf("%d shards", m.Shards))
	}
	if m.Mtp != "" {
		ex = append(ex, "mtp")
	}
	if m.Vision != "" {
		ex = append(ex, "vision")
	}
	return strings.Join(ex, " ")
}
func cmpS(a, b string, asc bool) bool {
	if a == b {
		return false
	}
	if asc {
		return a < b
	}
	return a > b
}
func cmpN(a, b int64, asc bool) bool {
	if a == b {
		return false
	}
	if asc {
		return a < b
	}
	return a > b
}
func sortByCol(col int) {
	uiMu.Lock()
	defer uiMu.Unlock()
	if col == sortCol {
		sortAsc = !sortAsc
	} else {
		sortCol = col
		sortAsc = true
	}
	selIdx = -1 // rows are rebuilt in the new order; a stale index points at another model
	less := func(a, b Model) bool {
		switch col {
		case 1:
			return cmpS(a.Quant, b.Quant, sortAsc)
		case 2:
			return cmpN(a.Size, b.Size, sortAsc)
		case 3:
			return cmpN(a.Ctx, b.Ctx, sortAsc)
		case 4:
			return cmpS(famLabel(a.Family), famLabel(b.Family), sortAsc)
		case 5:
			return cmpS(extrasOf(a), extrasOf(b), sortAsc)
		default:
			return cmpS(strings.ToLower(a.Name), strings.ToLower(b.Name), sortAsc)
		}
	}
	sort.SliceStable(uiModels, func(i, j int) bool { return less(uiModels[i], uiModels[j]) })
}
func doLaunch(form map[string]string) {
	if err := tryLaunch(form); err != nil {
		alert(err.Error())
		return
	}
	closeLaunch()
	curTab = 1
	pShowWin.Call(listH, swHide)
	pShowWin.Call(logH, swShow)
	pShowWin.Call(findH, swHide)
	pInvalid.Call(hwndMain, 0, 0)
}
func doSave() {
	d := dlgSet
	if d == nil {
		return
	}
	var dirs []string
	for _, l := range strings.Split(getT(d.ed["dirs"]), "\n") {
		if l = strings.TrimSpace(strings.TrimRight(l, "\r")); l != "" {
			dirs = append(dirs, l)
		}
	}
	setMu.Lock()
	sett.EnginePath = getT(d.ed["engine"])
	sett.RockPath = getT(d.ed["rock"])
	sett.ExtraDirs = dirs
	setMu.Unlock()
	saveSettings()
	closeSet()
	uiMu.Lock()
	scanning = true
	scanInfo = "rescanning..."
	uiMu.Unlock()
	go func() {
		setModels(scanModels(true))
		post(wmAppModels)
	}()
}
func guiMain() {
	runtime.LockOSThread()
	pDpiAw.Call(^uintptr(3))
	initGDI()
	initOutfit()
	if d, _, _ := pDpiSys.Call(); d > 0 {
		sc = float64(d) / 96
	}
	initFonts()
	h, _, _ := pGetMod.Call(0)
	hInst = h
	icc := struct{ sz, fl uint32 }{8, 0x1 | 0x2 | 0x4}
	pInitComctl.Call(uintptr(unsafe.Pointer(&icc)))
	cur, _, _ := pLoadCursor.Call(0, 32512)
	reg := func(class string, proc uintptr) {
		wc := wndclassex{style: 3, lpfn: proc, hInstance: hInst, hCursor: cur, hbrBackground: brBg, class: ptr(class)}
		wc.cbSize = uint32(unsafe.Sizeof(wc))
		pRegClass.Call(uintptr(unsafe.Pointer(&wc)))
	}
	reg("gufoDeskMain", syscall.NewCallback(wndMain))
	reg("gufoDeskLaunch", syscall.NewCallback(wndLaunch))
	reg("gufoDeskSet", syscall.NewCallback(wndSet))
	reg("gufoDeskModel", syscall.NewCallback(wndModel))
	createMainWindow()
	fillList()
	go pollLoop()
	var m msgT
	for {
		r, _, _ := pGetMsg.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0)
		if int32(r) <= 0 {
			break
		}
		if r, _, _ := pIsDlg.Call(m.hwnd, uintptr(unsafe.Pointer(&m))); r != 0 {
			continue
		}
		pTranslate.Call(uintptr(unsafe.Pointer(&m)))
		pDispatch.Call(uintptr(unsafe.Pointer(&m)))
	}
}
