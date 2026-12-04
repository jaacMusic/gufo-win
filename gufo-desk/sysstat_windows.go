//go:build windows

package main

import (
	"sync"
	"syscall"
	"time"
	"unsafe"
)

// Host metrics straight from kernel32 (same calls as the engine_console
// server) plus PDH for the GPU, sampled once per second in the background.

var (
	k32 = syscall.NewLazyDLL("kernel32.dll")
	pdh = syscall.NewLazyDLL("pdh.dll")

	procGetSystemTimes   = k32.NewProc("GetSystemTimes")
	procMemStatusEx      = k32.NewProc("GlobalMemoryStatusEx")
	procGetLogicalDrives = k32.NewProc("GetLogicalDrives")
	procGetDriveTypeW    = k32.NewProc("GetDriveTypeW")
	procDiskFreeSpaceW   = k32.NewProc("GetDiskFreeSpaceExW")
	procTickCount64      = k32.NewProc("GetTickCount64")
	procInstalledMem     = k32.NewProc("GetPhysicallyInstalledSystemMemory")
	procOpenProcess      = k32.NewProc("OpenProcess")
	procGetProcMemInfo   = k32.NewProc("K32GetProcessMemoryInfo")
	procCloseHandle      = k32.NewProc("CloseHandle")

	procPdhOpenQuery  = pdh.NewProc("PdhOpenQueryW")
	procPdhAddCounter = pdh.NewProc("PdhAddEnglishCounterW")
	procPdhCollect    = pdh.NewProc("PdhCollectQueryData")
	procPdhGetArray   = pdh.NewProc("PdhGetFormattedCounterArrayW")
)

type filetime struct{ lo, hi uint32 }

func ftU64(f filetime) uint64 { return uint64(f.hi)<<32 | uint64(f.lo) }

type memoryStatusEx struct {
	length               uint32
	memoryLoad           uint32
	totalPhys            uint64
	availPhys            uint64
	totalPageFile        uint64
	availPageFile        uint64
	totalVirtual         uint64
	availVirtual         uint64
	availExtendedVirtual uint64
}

var cpuPrev struct{ idle, k, u uint64 }

var (
	gpuMu     sync.Mutex
	gpuUtil   float64
	gpuMemGB  float64
	gpuTotGB  float64
)

// Physical RAM the firmware did not hand to Windows is the UMA frame buffer,
// i.e. the GPU's usable video memory on an APU.
func vramTotalGB() float64 {
	var kb uint64
	if r, _, _ := procInstalledMem.Call(uintptr(unsafe.Pointer(&kb))); r == 0 {
		return 0
	}
	var ms memoryStatusEx
	ms.length = uint32(unsafe.Sizeof(ms))
	if r, _, _ := procMemStatusEx.Call(uintptr(unsafe.Pointer(&ms))); r == 0 {
		return 0
	}
	if kb<<10 > ms.totalPhys {
		return float64(kb<<10-ms.totalPhys) / (1 << 30)
	}
	return 0
}

func startSampler() { go gpuLoop() }

func sample() map[string]any {
	out := map[string]any{}
	var idle, k, u filetime
	if r, _, _ := procGetSystemTimes.Call(
		uintptr(unsafe.Pointer(&idle)), uintptr(unsafe.Pointer(&k)), uintptr(unsafe.Pointer(&u))); r != 0 {
		i, kk, uu := ftU64(idle), ftU64(k), ftU64(u)
		di, dk, du := i-cpuPrev.idle, kk-cpuPrev.k, uu-cpuPrev.u
		cpuPrev.idle, cpuPrev.k, cpuPrev.u = i, kk, uu
		if tot := di + dk + du; tot > 0 {
			out["cpu"] = 100 * float64(dk+du) / float64(tot)
		}
	}
	var ms memoryStatusEx
	ms.length = uint32(unsafe.Sizeof(ms))
	if r, _, _ := procMemStatusEx.Call(uintptr(unsafe.Pointer(&ms))); r != 0 {
		out["ramTotal"] = ms.totalPhys
		out["ramAvail"] = ms.availPhys
	}
	t, _, _ := procTickCount64.Call()
	out["uptime"] = t / 1000
	gpuMu.Lock()
	out["gpu"] = gpuUtil
	out["gpuMemGB"] = gpuMemGB
	out["gpuTotGB"] = gpuTotGB
	gpuMu.Unlock()
	out["disks"] = diskList()
	if pid := engPid(); pid != 0 {
		out["engineRamGB"] = procWorkingSet(pid)
	}
	return out
}

func diskList() []map[string]any {
	mask, _, _ := procGetLogicalDrives.Call()
	var out []map[string]any
	for i := 0; i < 26; i++ {
		if mask&(1<<i) == 0 {
			continue
		}
		root := string(rune('A'+i)) + `:\`
		p, err := syscall.UTF16PtrFromString(root)
		if err != nil {
			continue
		}
		if t, _, _ := procGetDriveTypeW.Call(uintptr(unsafe.Pointer(p))); t != 3 { // DRIVE_FIXED
			continue
		}
		var freeAvail, total, free uint64
		if r, _, _ := procDiskFreeSpaceW.Call(uintptr(unsafe.Pointer(p)),
			uintptr(unsafe.Pointer(&freeAvail)), uintptr(unsafe.Pointer(&total)),
			uintptr(unsafe.Pointer(&free))); r == 0 || total == 0 {
			continue
		}
		out = append(out, map[string]any{"name": root, "free": freeAvail, "total": total})
	}
	return out
}

type procMemCounters struct {
	cb                uint32
	pageFaultCount    uint32
	peakWorkingSet    uintptr
	workingSet        uintptr
	quotaPeakPaged    uintptr
	quotaPaged        uintptr
	quotaPeakNonPaged uintptr
	quotaNonPaged     uintptr
	pagefileUsage     uintptr
	peakPagefileUsage uintptr
}

func procWorkingSet(pid int) float64 {
	h, _, _ := procOpenProcess.Call(0x1010, 0, uintptr(pid)) // QUERY_LIMITED | VM_READ
	if h == 0 {
		return 0
	}
	defer procCloseHandle.Call(h)
	var c procMemCounters
	c.cb = uint32(unsafe.Sizeof(c))
	if r, _, _ := procGetProcMemInfo.Call(h, uintptr(unsafe.Pointer(&c)), uintptr(c.cb)); r == 0 {
		return 0
	}
	return float64(c.workingSet) / (1 << 30)
}

// ---------- GPU via PDH ----------

// PDH_FMT_COUNTERVALUE_ITEM_W: LPWSTR szName followed by PDH_FMT_COUNTERVALUE
// (DWORD CStatus, padding, double doubleValue). 24 bytes on x64.
type pdhItem struct {
	name *uint16
	val  struct {
		status uint32
		_      uint32
		value  float64
	}
}

const (
	pdhFmtDouble = 0x00000200
	pdhMoreData  = 0x800007D2 // PDH_MORE_DATA (0x800007D3 is a different PDH status)
)

func pdhSum(c uintptr) (float64, bool) {
	// PdhGetFormattedCounterArrayW(hCounter, format, lpdwBufferSize, lpdwItemCount, items)
	var sz, n uint32
	r, _, _ := procPdhGetArray.Call(c, pdhFmtDouble,
		uintptr(unsafe.Pointer(&sz)), uintptr(unsafe.Pointer(&n)), 0)
	if r != pdhMoreData || sz == 0 {
		return 0, false
	}
	buf := make([]byte, sz)
	r, _, _ = procPdhGetArray.Call(c, pdhFmtDouble,
		uintptr(unsafe.Pointer(&sz)), uintptr(unsafe.Pointer(&n)), uintptr(unsafe.Pointer(&buf[0])))
	if r != 0 {
		return 0, false
	}
	var sum float64
	if n > 0 && sz >= n*uint32(unsafe.Sizeof(pdhItem{})) {
		for _, it := range unsafe.Slice((*pdhItem)(unsafe.Pointer(&buf[0])), int(n)) {
			sum += it.val.value
		}
	}
	return sum, true
}

func gpuLoop() {
	var q uintptr
	if r, _, _ := procPdhOpenQuery.Call(0, 0, uintptr(unsafe.Pointer(&q))); r != 0 {
		return
	}
	gpuMu.Lock()
	gpuTotGB = vramTotalGB()
	gpuMu.Unlock()
	add := func(path string) uintptr {
		var h uintptr
		p, err := syscall.UTF16PtrFromString(path)
		if err != nil {
			return 0
		}
		if r, _, _ := procPdhAddCounter.Call(q, uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&h))); r != 0 {
			return 0
		}
		return h
	}
	cUtil := add(`\GPU Engine(*)\Utilization Percentage`)
	cDed := add(`\GPU Adapter Memory(*)\Dedicated Usage`)
	cShared := add(`\GPU Adapter Memory(*)\Shared Usage`)
	procPdhCollect.Call(q)
	for {
		time.Sleep(time.Second)
		if r, _, _ := procPdhCollect.Call(q); r != 0 {
			continue
		}
		gpuMu.Lock()
		if cUtil != 0 {
			if v, ok := pdhSum(cUtil); ok {
				gpuUtil = min(v, 100)
			}
		}
		var ded, mem float64
		if cDed != 0 {
			if v, ok := pdhSum(cDed); ok {
				ded = v
			}
		}
		if cShared != 0 {
			if v, ok := pdhSum(cShared); ok {
				mem = v
			}
		}
		// On an APU "dedicated" is the carved-out VRAM the driver has in use, so
		// both pools count toward GPU memory.
		gpuMemGB = (ded + mem) / (1 << 30)
		gpuMu.Unlock()
	}
}
