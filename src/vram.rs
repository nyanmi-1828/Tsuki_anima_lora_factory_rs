//! RAII GPU buffers and 256-byte aligned static VRAM scratch arena.

use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;

use crate::bf16::Bf16;
use crate::cuda_ffi::{
    check_rc, last_error_message, tsuki_cuda_free, tsuki_cuda_malloc, tsuki_cuda_memcpy_d2d,
    tsuki_cuda_memcpy_d2h, tsuki_cuda_memcpy_h2d, tsuki_cuda_memset,
};

pub const VRAM_ALIGN_BYTES: usize = 256;

#[inline]
pub const fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 {
        return None;
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    match checked_align_up(value, align) {
        Some(v) => v,
        None => usize::MAX,
    }
}

/// RAII device buffer allocated via `cudaMalloc` and freed on `Drop` (`!Send`, `!Sync`).
pub struct GpuBuf {
    ptr: *mut c_void,
    len_bytes: usize,
}

impl GpuBuf {
    pub fn alloc(len_bytes: usize) -> Result<Self, String> {
        if len_bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len_bytes: 0,
            });
        }
        let ptr = unsafe { tsuki_cuda_malloc(len_bytes) };
        if ptr.is_null() {
            return Err(format!(
                "cudaMalloc({len_bytes} bytes) failed: {}",
                last_error_message()
            ));
        }
        Ok(Self { ptr, len_bytes })
    }

    pub fn alloc_bf16(len_elems: usize) -> Result<Self, String> {
        let bytes = len_elems
            .checked_mul(std::mem::size_of::<Bf16>())
            .ok_or_else(|| "byte size overflow in GpuBuf::alloc_bf16".to_string())?;
        Self::alloc(bytes)
    }

    pub fn alloc_f32(len_elems: usize) -> Result<Self, String> {
        let bytes = len_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "byte size overflow in GpuBuf::alloc_f32".to_string())?;
        Self::alloc(bytes)
    }

    pub fn alloc_f64(len_elems: usize) -> Result<Self, String> {
        let bytes = len_elems
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "byte size overflow in GpuBuf::alloc_f64".to_string())?;
        Self::alloc(bytes)
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn as_bf16_ptr(&self) -> *const u16 {
        self.ptr as *const u16
    }

    #[inline]
    pub fn as_bf16_mut_ptr(&mut self) -> *mut u16 {
        self.ptr as *mut u16
    }

    #[inline]
    pub fn as_f32_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    #[inline]
    pub fn as_f32_mut_ptr(&mut self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn zero(&mut self) -> Result<(), String> {
        if self.len_bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memset(self.ptr, 0, self.len_bytes) };
        check_rc(rc, "tsuki_cuda_memset")
    }

    pub fn copy_from_slice_u8(&mut self, src: &[u8]) -> Result<(), String> {
        if src.len() > self.len_bytes {
            return Err(format!(
                "copy_from_slice_u8 overflow: src={} > buf={}",
                src.len(),
                self.len_bytes
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len()) };
        check_rc(rc, "tsuki_cuda_memcpy_h2d")
    }

    pub fn copy_to_vec_u8(&self, len_bytes: usize) -> Result<Vec<u8>, String> {
        if len_bytes > self.len_bytes {
            return Err(format!(
                "copy_to_vec_u8 overflow: requested={len_bytes} > buf={}",
                self.len_bytes
            ));
        }
        let mut out = vec![0u8; len_bytes];
        if len_bytes == 0 {
            return Ok(out);
        }
        let rc = unsafe { tsuki_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, len_bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_d2h")?;
        Ok(out)
    }

    pub fn copy_from_bf16(&mut self, src: &[Bf16]) -> Result<(), String> {
        let bytes = src.len() * std::mem::size_of::<Bf16>();
        if bytes > self.len_bytes {
            return Err(format!(
                "copy_from_bf16 overflow: src_bytes={bytes} > buf={}",
                self.len_bytes
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_h2d(bf16)")
    }

    pub fn copy_to_bf16(&self, count: usize) -> Result<Vec<Bf16>, String> {
        let bytes = count * std::mem::size_of::<Bf16>();
        if bytes > self.len_bytes {
            return Err(format!(
                "copy_to_bf16 overflow: requested={bytes} > buf={}",
                self.len_bytes
            ));
        }
        let mut out = vec![Bf16::ZERO; count];
        if bytes == 0 {
            return Ok(out);
        }
        let rc = unsafe { tsuki_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_d2h(bf16)")?;
        Ok(out)
    }

    pub fn copy_from_f32(&mut self, src: &[f32]) -> Result<(), String> {
        let bytes = src.len() * std::mem::size_of::<f32>();
        if bytes > self.len_bytes {
            return Err(format!(
                "copy_from_f32 overflow: src_bytes={bytes} > buf={}",
                self.len_bytes
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_h2d(f32)")
    }

    pub fn copy_to_f32(&self, count: usize) -> Result<Vec<f32>, String> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes > self.len_bytes {
            return Err(format!(
                "copy_to_f32 overflow: requested={bytes} > buf={}",
                self.len_bytes
            ));
        }
        let mut out = vec![0.0f32; count];
        if bytes == 0 {
            return Ok(out);
        }
        let rc = unsafe { tsuki_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_d2h(f32)")?;
        Ok(out)
    }

    pub fn copy_to_f64(&self, count: usize) -> Result<Vec<f64>, String> {
        let bytes = count * std::mem::size_of::<f64>();
        if bytes > self.len_bytes {
            return Err(format!(
                "copy_to_f64 overflow: requested={bytes} > buf={}",
                self.len_bytes
            ));
        }
        let mut out = vec![0.0f64; count];
        if bytes == 0 {
            return Ok(out);
        }
        let rc = unsafe { tsuki_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr, bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_d2h(f64)")?;
        Ok(out)
    }

    pub(crate) unsafe fn copy_from_pod_slice<T: Copy>(&mut self, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src);
        let raw = std::slice::from_raw_parts(src.as_ptr() as *const u8, bytes);
        self.copy_from_slice_u8(raw)
    }

    pub fn copy_from_device(&mut self, src: &GpuBuf, len_bytes: usize) -> Result<(), String> {
        if len_bytes > self.len_bytes || len_bytes > src.len_bytes {
            return Err(format!(
                "copy_from_device out of bounds: len={len_bytes}, dst={}, src={}",
                self.len_bytes, src.len_bytes
            ));
        }
        if len_bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_d2d(self.ptr, src.ptr, len_bytes) };
        check_rc(rc, "tsuki_cuda_memcpy_d2d")
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = tsuki_cuda_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[derive(Debug)]
pub struct ArenaSlice<'a> {
    ptr: *mut c_void,
    len_bytes: usize,
    offset: usize,
    _life: PhantomData<&'a ()>,
}

impl<'a> ArenaSlice<'a> {
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn check_bytes(&self, required: usize, ctx: &str) -> Result<(), String> {
        if self.len_bytes < required {
            Err(format!(
                "ArenaSlice too small in {ctx}: has {} bytes, requires {required}",
                self.len_bytes
            ))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn as_bf16_ptr(&self) -> *const u16 {
        self.ptr as *const u16
    }

    #[inline]
    pub fn as_bf16_mut_ptr(&self) -> *mut u16 {
        self.ptr as *mut u16
    }

    #[inline]
    pub fn as_f32_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    #[inline]
    pub fn as_f32_mut_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn copy_from_bf16(&mut self, src: &[Bf16]) -> Result<(), String> {
        let bytes = src
            .len()
            .checked_mul(std::mem::size_of::<Bf16>())
            .ok_or_else(|| "copy_from_bf16 byte size overflow".to_string())?;
        self.check_bytes(bytes, "ArenaSlice::copy_from_bf16")?;
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, bytes) };
        check_rc(rc, "ArenaSlice::copy_from_bf16")
    }

    pub fn copy_from_f32(&mut self, src: &[f32]) -> Result<(), String> {
        let bytes = src
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "copy_from_f32 byte size overflow".to_string())?;
        self.check_bytes(bytes, "ArenaSlice::copy_from_f32")?;
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { tsuki_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, bytes) };
        check_rc(rc, "ArenaSlice::copy_from_f32")
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ArenaMark(usize);

impl ArenaMark {
    #[inline]
    pub fn offset(self) -> usize {
        self.0
    }
}

/// RAII arena guard: restores arena bump offset automatically when dropped.
pub struct ArenaScope<'a> {
    arena: &'a VramArena,
    mark: usize,
    depth: usize,
}

impl<'a> ArenaScope<'a> {
    #[inline]
    fn check_top(&self, op: &str) -> Result<(), String> {
        let cur = self.arena.active_depth.get();
        if self.depth != cur {
            Err(format!(
                "VramArena LIFO violation in {op}: scope depth {} != active depth {cur}",
                self.depth
            ))
        } else {
            Ok(())
        }
    }

    pub fn alloc_bytes(&self, len_bytes: usize) -> Result<ArenaSlice<'_>, String> {
        self.check_top("alloc_bytes")?;
        self.arena.alloc_bytes(len_bytes)
    }

    pub fn alloc_bf16(&self, count: usize) -> Result<ArenaSlice<'_>, String> {
        self.check_top("alloc_bf16")?;
        self.arena.alloc_bf16(count)
    }

    pub fn alloc_f32(&self, count: usize) -> Result<ArenaSlice<'_>, String> {
        self.check_top("alloc_f32")?;
        self.arena.alloc_f32(count)
    }

    pub fn subscope(&mut self) -> ArenaScope<'_> {
        let cur = self.arena.active_depth.get();
        assert_eq!(
            self.depth, cur,
            "VramArena::subscope LIFO violation: scope depth {} != active depth {cur}",
            self.depth
        );
        let next = cur + 1;
        self.arena.active_depth.set(next);
        ArenaScope {
            arena: self.arena,
            mark: self.arena.offset.get(),
            depth: next,
        }
    }

    /// Creates a nested LIFO scope that preserves slices already allocated in `self`.
    pub fn child(&self) -> Result<ArenaScope<'_>, String> {
        self.check_top("child")?;
        let next = self.depth + 1;
        self.arena.active_depth.set(next);
        Ok(ArenaScope {
            arena: self.arena,
            mark: self.arena.offset.get(),
            depth: next,
        })
    }
}

impl Drop for ArenaScope<'_> {
    fn drop(&mut self) {
        let cur_depth = self.arena.active_depth.get();
        let cur_off = self.arena.offset.get();
        if !std::thread::panicking() {
            assert_eq!(
                cur_depth, self.depth,
                "VramArena ArenaScope dropped out of LIFO order (expected depth {}, active {cur_depth})",
                self.depth
            );
            assert!(
                cur_off >= self.mark,
                "VramArena offset corruption on Drop ({cur_off} < mark {})",
                self.mark
            );
        }
        self.arena.active_depth.set(self.depth.saturating_sub(1));
        self.arena.offset.set(self.mark);
    }
}

/// Static upfront bump-allocator VRAM arena with 256-byte alignment.
pub struct VramArena {
    buf: GpuBuf,
    offset: Cell<usize>,
    peak: Cell<usize>,
    active_depth: Cell<usize>,
}

impl VramArena {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let aligned_cap = checked_align_up(capacity_bytes, VRAM_ALIGN_BYTES)
            .ok_or_else(|| "VramArena capacity alignment overflow".to_string())?;
        let buf = GpuBuf::alloc(aligned_cap)?;
        Ok(Self {
            buf,
            offset: Cell::new(0),
            peak: Cell::new(0),
            active_depth: Cell::new(0),
        })
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.buf.len_bytes()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    #[inline]
    pub fn peak_bytes(&self) -> usize {
        self.peak.get()
    }

    pub fn alloc_bytes(&self, len_bytes: usize) -> Result<ArenaSlice<'_>, String> {
        let aligned_offset = checked_align_up(self.offset.get(), VRAM_ALIGN_BYTES)
            .ok_or_else(|| "VramArena alignment overflow".to_string())?;
        let padded_len = checked_align_up(len_bytes.max(1), VRAM_ALIGN_BYTES)
            .ok_or_else(|| "VramArena alignment overflow".to_string())?;
        let next_offset = aligned_offset
            .checked_add(padded_len)
            .ok_or_else(|| "VramArena offset overflow".to_string())?;
        if next_offset > self.buf.len_bytes() {
            return Err(format!(
                "VramArena OOM: requested {len_bytes} bytes (aligned {padded_len}) at offset {aligned_offset}, capacity {}",
                self.buf.len_bytes()
            ));
        }
        let ptr = if self.buf.ptr.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { (self.buf.ptr as *mut u8).add(aligned_offset) as *mut c_void }
        };
        self.offset.set(next_offset);
        if next_offset > self.peak.get() {
            self.peak.set(next_offset);
        }
        Ok(ArenaSlice {
            ptr,
            len_bytes,
            offset: aligned_offset,
            _life: PhantomData,
        })
    }

    pub fn alloc_bf16(&self, count: usize) -> Result<ArenaSlice<'_>, String> {
        let bytes = count
            .checked_mul(std::mem::size_of::<Bf16>())
            .ok_or_else(|| "VramArena alloc_bf16 overflow".to_string())?;
        self.alloc_bytes(bytes)
    }

    pub fn alloc_f32(&self, count: usize) -> Result<ArenaSlice<'_>, String> {
        let bytes = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "VramArena alloc_f32 overflow".to_string())?;
        self.alloc_bytes(bytes)
    }

    #[inline]
    pub fn scope(&mut self) -> ArenaScope<'_> {
        let cur = self.active_depth.get();
        let next = cur + 1;
        self.active_depth.set(next);
        ArenaScope {
            arena: self,
            mark: self.offset.get(),
            depth: next,
        }
    }

    #[inline]
    pub fn mark(&self) -> ArenaMark {
        ArenaMark(self.offset.get())
    }

    pub fn restore(&mut self, mark: ArenaMark) -> Result<(), String> {
        let cur = self.offset.get();
        if mark.0 > cur {
            return Err(format!(
                "Invalid ArenaMark offset {} > current offset {cur}",
                mark.0
            ));
        }
        self.offset.set(mark.0);
        Ok(())
    }

    pub fn reset(&mut self) {
        assert_eq!(self.active_depth.get(), 0, "VramArena::reset called while ArenaScope is active");
        self.offset.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_up_256() {
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
        assert_eq!(checked_align_up(usize::MAX - 10, 256), None);
        assert_eq!(checked_align_up(257, 0), None);
    }

    #[test]
    fn test_arena_mark_restore_bounds() {
        let mut arena = VramArena::new(0).expect("zero arena");
        let m0 = arena.mark();
        assert_eq!(m0.offset(), 0);
        arena.restore(m0).expect("restore 0");
        assert!(arena.restore(ArenaMark(256)).is_err());
        assert!(VramArena::new(usize::MAX).is_err());

        {
            let mut scope = arena.scope();
            assert_eq!(scope.arena.used_bytes(), 0);
            assert!(scope.alloc_bytes(1).is_err());
            let dummy = ArenaSlice {
                ptr: std::ptr::null_mut(),
                len_bytes: 16,
                offset: 0,
                _life: PhantomData,
            };
            assert!(dummy.check_bytes(16, "exact").is_ok());
            assert!(dummy.check_bytes(17, "too small").is_err());
            let _sub = scope.subscope();
        }
        assert_eq!(arena.used_bytes(), 0);
    }

    #[test]
    fn test_arena_scope_lifo_guard() {
        let _dev = crate::cuda_ffi::CudaDevice::init(0).expect("cuda init");
        let mut arena = VramArena::new(4096).expect("4k arena");
        {
            let parent = arena.scope();
            let _a = parent.alloc_bytes(256).expect("alloc in parent");
            {
                let child = parent.child().expect("first child");
                assert!(parent.alloc_bytes(256).is_err(), "parent alloc while child alive must err");
                assert!(parent.child().is_err(), "second sibling child must err");
                let _b = child.alloc_bytes(256).expect("alloc in child");
            }
            // After child drops, parent can allocate and open another child again
            let _c = parent.alloc_bytes(256).expect("alloc after child dropped");
            let child2 = parent.child().expect("second sequential child");
            let _d = child2.alloc_bytes(256).expect("alloc in child2");
        }
        assert_eq!(arena.used_bytes(), 0);
    }
}
