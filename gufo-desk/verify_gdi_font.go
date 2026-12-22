//go:build ignore

// verify_gdi_font.go — standalone check that GDI picks the right Outfit weight.
// run: go run verify_gdi_font.go
package main

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

var (
	gdi32                 = syscall.NewLazyDLL("gdi32.dll")
	pAddFontMem           = gdi32.NewProc("AddFontMemResourceEx")
	pRemoveFontMem        = gdi32.NewProc("RemoveFontResourceEx")
	pCreateFontW          = gdi32.NewProc("CreateFontW")
	pGetTextFaceW         = gdi32.NewProc("GetTextFaceW")
	pGetTextExtent        = gdi32.NewProc("GetTextExtentPoint32W")
	pSelectObject         = gdi32.NewProc("SelectObject")
	pGetObjectW           = gdi32.NewProc("GetObjectW")
	user32                = syscall.NewLazyDLL("user32.dll")
	pCreateWindowExW      = user32.NewProc("CreateWindowExW")
	pRegisterClassExW     = user32.NewProc("RegisterClassExW")
)

type logFontW struct {
	Height, Width, Escapement, Orientation, Weight int32
	Italic, Underline, StrikeOut, CharSet, OutPrecision, ClipPrecision, Quality, PitchAndFamily int32
	FaceName [32]uint16
}

func ptr(s string) *uint16 {
	u := make([]uint16, len(s)+1)
	for i, r := range s {
		u[i] = uint16(r)
	}
	return &u[0]
}

func main() {
	// load the three faces
	var handles []uintptr
	for _, f := range []string{
		`fonts\Outfit-Regular.ttf`,
		`fonts\Outfit-Bold.ttf`,
		`fonts\Outfit-Black.ttf`,
	} {
		b, err := os.ReadFile(f)
		if err != nil {
			fmt.Println("read err", err)
			return
		}
		var n uint32
		h, _, _ := pAddFontMem.Call(uintptr(unsafe.Pointer(&b[0])), uintptr(len(b)), 0, uintptr(unsafe.Pointer(&n)))
		if h == 0 {
			fmt.Println("AddFontMemResourceEx failed for", f)
			return
		}
		handles = append(handles, h)
		fmt.Printf("loaded %s (%d glyphs registered)\n", f, n)
	}

	// need an HDC: create a tiny message-only-ish window
	hinst, _, _ := syscall.GetModuleHandleEx(0, "", nil)
	_ = hinst
	// register a class
	type wndclass struct {
		style            uint32
		lpfnWndProc      uintptr
		cbClsExtra       int32
		cbWndExtra       int32
		hInstance        uintptr
		hIcon, hCursor   uintptr
		hbrBackground    uintptr
		lpszMenuName     uintptr
		lpszClassName    uintptr
		hIconSm          uintptr
	}
	wc := wndclass{lpfnWndProc: syscall.NewCallback(func(hwnd uintptr, msg, wp, lp uintptr) uintptr {
		return 0
	}), hInstance: hinst, lpszClassName: uintptr(ptr("GDIVerifyClass"))}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc)))
	hwnd, _, _ := pCreateWindowExW.Call(0, uintptr(ptr("GDIVerifyClass")), uintptr(ptr("t")), 0, 0, 0, 10, 10, 0, 0, hinst, 0)
	if hwnd == 0 {
		fmt.Println("CreateWindow failed")
		return
	}
	hdc, _, _ := user32.NewProc("GetDC").Call(hwnd)

	text := "Handgloves 0123"
	for _, w := range []int32{400, 700, 900} {
		lf := logFontW{Height: -28, Weight: w}
		copy(lf.FaceName[:], ptr("Outfit"))
		hfont, _, _ := pCreateFontW.Call(
			uintptr(-28), 0, 0, 0, uintptr(w), 0, 0, 0,
			1, 0, 0, 5, 0x30, uintptr(unsafe.Pointer(&lf.FaceName[0])))
		if hfont == 0 {
			fmt.Printf("weight %d: CreateFont failed\n", w)
			continue
		}
		old, _, _ := pSelectObject.Call(hdc, hfont)
		// read back actual matched face + extent
		var buf [64]uint16
		pGetTextFaceW.Call(hdc, 64, uintptr(unsafe.Pointer(&buf[0])))
		face := syscall.UTF16ToString(buf[:])
		var sz struct{ x, y int32 }
		pGetTextExtent.Call(hdc, uintptr(ptr(text)), uintptr(len([]rune(text))), uintptr(unsafe.Pointer(&sz)))
		// LOGFONT readback
		var rb logFontW
		pGetObjectW.Call(hfont, uintptr(unsafe.Sizeof(rb)), uintptr(unsafe.Pointer(&rb)))
		rbFace := syscall.UTF16ToString(rb.FaceName[:])
		fmt.Printf("weight %d -> face=%q readbackFace=%q readbackWeight=%d extent=%dx%d\n",
			w, face, rbFace, rb.Weight, sz.x, sz.y)
		pSelectObject.Call(hdc, old)
	}
	for _, h := range handles {
		pRemoveFontMem.Call(h, 0)
	}
	fmt.Println("done")
}
