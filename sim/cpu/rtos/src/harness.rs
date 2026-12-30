//! Vendor-agnostic Unicorn 2.1.5 ARM32 Cortex-A7 + VFPv4/NEON RTOS execution
//! harness (`W^X` arenas, AAPCS sentinels, stack redzones, MMIO stubs, and
//! freestanding C++17 code-cave overlays), currently wired to Ricoh GR
//! `A7RTOS` image fixtures ([`crate::targets::ricoh_gr`]).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use serde::{Deserialize, Serialize};
use unicorn_engine::unicorn_const::{Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{ArmCpuModel, RegisterARM, RegisterARMCP, Unicorn};

use crate::error::{EmuError, MemoryFaultKind, RedzoneZone};
use crate::firmware::{page_align_up, A7RtosImage, AddrRange, PAGE_SIZE};

/// Isolated 64 KiB call-stack mapping (surrounded by unmapped guard pages).
pub const STACK_BASE_VA: u32 = 0x5f00_0000;
pub const STACK_SIZE: u32 = 0x0001_0000;
/// Canonical 16-byte-aligned caller `sp` (leaving a 4 KiB upper redzone page).
pub const CALLER_SP_VA: u32 = 0x5f00_f000;
/// Guard-canary bytes verified above `CALLER_SP_VA` and at `STACK_BASE_VA` on every call.
pub const REDZONE_BYTES: u32 = 256;

/// Isolated 252 KiB scratch arena for synthetic `this` objects, waveforms, and outputs.
pub const SCRATCH_BASE_VA: u32 = 0x5f10_0000;
pub const SCRATCH_SIZE: u32 = 0x0003_f000;
/// Dedicated 4 KiB RAM page for freestanding code-cave runtime config & telemetry (GR III/IIIx).
pub const HOOK_RAM_BASE_VA: u32 = 0x5f13_f000;
pub const HOOK_RAM_SIZE: u32 = 0x0000_1000;

/// Dedicated 8 KiB GR IV `AF_STATE_4K` + `AF_STAGE_4K` window (`0x58fe_0000..0x58fe_2000`)
/// inside the unallocated `AP=3` cached RW DRAM gap (`0x5883_9080..0x5900_0000`), strictly
/// outside named pools (`0x5900_0000..0x8000_0000`) and sibling RW (`0x58fe_2000..0x58fe_4000`).
pub const GR4_AF_RW_BASE_VA: u32 = 0x58fe_0000;
pub const GR4_AF_RW_SIZE: u32 = 0x0000_2000;

/// Isolated 256 KiB heap arena backing explicit `RtosStub::BumpAlloc` stubs.
pub const HEAP_BASE_VA: u32 = 0x5f20_0000;
pub const HEAP_SIZE: u32 = 0x0004_0000;

/// Read+exec return-sentinel page assigned to `lr` for every harnessed call.
pub const RETURN_TRAMPOLINE_VA: u32 = 0x5fff_0000;

/// Default per-call instruction watchdog (`100,000` instructions).
pub const DEFAULT_MAX_INSTRUCTIONS: u64 = 100_000;

/// CPSR bits cleared before every call: condition/saturation flags `N/Z/C/V/Q`
/// `[31:27]`, Thumb-2 `IT[1:0]` `[26:25]`, Jazelle `J` `[24]`, SIMD `GE[3:0]`
/// `[19:16]`, Thumb-2 `IT[7:2]` `[15:10]`, and Thumb `T` `[5]` (`emu_start`
/// re-asserts `T` iff `entry_va[0] == 1`). Clearing `IT[7:0]` and `J` prevents
/// stale predication from leaking across a faulted Thumb-2 call on harness reuse.
const CPSR_ENTRY_CLEAR_MASK: u32 = 0xff0f_fc20;

/// Thumb-2 `IT[7:0]` bits inside `CPSR` (`IT[1:0]` at `[26:25]`, `IT[7:2]` at
/// `[15:10]`).
const CPSR_IT_MASK: u32 = 0x0600_fc00;

/// CPSR bits that must remain invariant across a normal AAPCS function return:
/// processor mode `[4:0]`, Thumb state `T` `[5]` (cleared on ARM return sentinel),
/// interrupt masks `I/F/A` `[8:6]`, endianness `E` `[9]`, Thumb-2 `IT[7:0]`
/// (`[15:10]` and `[26:25]`, must be `0`), and Jazelle `J` `[24]` (must be `0`).
const CPSR_INVARIANT_MASK: u32 = 0x0700_ffff;

/// Distinct non-trivial sentinels pre-seeded into AAPCS callee-saved `r4..r11`.
pub const CALLEE_SAVED_GPR_SENTINELS: [u32; 8] = [
    0xc411_ee04,
    0x5a5a_bee5,
    0x6c0d_e606,
    0x7f7f_1357,
    0x8bad_f008,
    0x99a5_3c99,
    0xa10a_cafe,
    0xb11b_d00d,
];

/// Distinct non-trivial 64-bit sentinels pre-seeded into AAPCS VFP/NEON `d8..d15`.
pub const CALLEE_SAVED_VFP_SENTINELS: [u64; 8] = [
    0x3ff5_5555_d808_cafe,
    0xc024_9abc_d909_1357,
    0x4059_1234_da0a_9bdf,
    0xbfe6_2e42_db0b_2468,
    0x4009_21fb_dc0c_ace0,
    0xc012_3456_dd0d_f00d,
    0x3fd5_5555_de0e_a55a,
    0xc070_0001_df0f_3cc3,
];

const CALLEE_SAVED_GPRS: [(&str, RegisterARM); 8] = [
    ("r4", RegisterARM::R4),
    ("r5", RegisterARM::R5),
    ("r6", RegisterARM::R6),
    ("r7", RegisterARM::R7),
    ("r8", RegisterARM::R8),
    ("r9", RegisterARM::R9),
    ("r10", RegisterARM::R10),
    ("r11", RegisterARM::R11),
];

const CALLEE_SAVED_VFPS: [(&str, RegisterARM); 8] = [
    ("d8", RegisterARM::D8),
    ("d9", RegisterARM::D9),
    ("d10", RegisterARM::D10),
    ("d11", RegisterARM::D11),
    ("d12", RegisterARM::D12),
    ("d13", RegisterARM::D13),
    ("d14", RegisterARM::D14),
    ("d15", RegisterARM::D15),
];

/// One audited non-stack memory store executed by guest ARM/Thumb code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryWriteRecord {
    pub pc: u32,
    pub addr: u32,
    pub size: u32,
    pub value: u64,
}

/// One deterministic RTOS boundary stub invocation captured during a call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StubHit {
    pub stub_va: u32,
    pub name: String,
    pub r0_in: u32,
    pub r1_in: u32,
    pub r0_out: u32,
}

/// Explicit deterministic replacement behavior at a stubbed RTOS function entry.
#[derive(Clone)]
pub enum StubAction {
    /// Immediately returns the given 32-bit value in `r0` via `BX lr`.
    ReturnConst(u32),
    /// Immediately returns void (`r0` unchanged) via `BX lr`.
    ReturnVoid,
    /// Allocates `r0` bytes (8-byte aligned) from the isolated heap arena.
    BumpAlloc,
    /// Pure deterministic callback receiving `[r0, r1, r2, r3]` and returning `r0`.
    Callback(Rc<dyn Fn([u32; 4]) -> u32>),
    /// Pure deterministic callback receiving `([r0, r1, r2, r3], [sp + 0])` and returning `r0`.
    CallbackWithStack(Rc<dyn Fn([u32; 4], u32) -> u32>),
}

#[derive(Clone)]
struct RegisteredStub {
    name: String,
    action: StubAction,
}

/// Input specification for invoking a single guest `A7RTOS` routine.
#[derive(Debug, Clone)]
pub struct CallSpec {
    /// Target function VA; set bit 0 (`va | 1`) for Thumb/Thumb-2 entry.
    pub entry_va: u32,
    /// AAPCS integer argument registers `r0..r3`.
    pub args: [u32; 4],
    /// Additional 32-bit AAPCS stack arguments placed at `[sp + 0]`, `[sp + 4]`, ...
    pub stack_args: Vec<u32>,
    /// Optional hard-float `s0..s3` arguments (written before entry).
    pub s_args: [f32; 4],
    /// Hard instruction ceiling before aborting with [`EmuError::InstructionBudgetExceeded`].
    pub max_instructions: u64,
    /// Exhaustive allowlist of non-stack writable guest ranges for this call.
    /// Any write outside the active stack frame and outside these ranges fails
    /// closed with [`EmuError::UnexpectedMemoryWrite`].
    pub allowed_write_ranges: Vec<AddrRange>,
}

impl CallSpec {
    pub fn new(entry_va: u32, args: [u32; 4]) -> Self {
        Self {
            entry_va,
            args,
            stack_args: Vec::new(),
            s_args: [0.0; 4],
            max_instructions: DEFAULT_MAX_INSTRUCTIONS,
            allowed_write_ranges: Vec::new(),
        }
    }

    pub fn with_stack_args(mut self, stack_args: Vec<u32>) -> Self {
        self.stack_args = stack_args;
        self
    }

    pub fn with_allowed_writes(mut self, ranges: Vec<AddrRange>) -> Self {
        self.allowed_write_ranges = ranges;
        self
    }

    pub fn with_max_instructions(mut self, max_instructions: u64) -> Self {
        self.max_instructions = max_instructions;
        self
    }
}

/// Verified result of a completed guest function call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallOutcome {
    pub r0: u32,
    pub r1: u32,
    /// Hard-float single-precision return register `s0` (raw IEEE-754 bits).
    pub s0_bits: u32,
    /// Hard-float double-precision return register `d0` (raw IEEE-754 bits).
    pub d0_bits: u64,
    pub instructions_executed: u64,
    pub stack_writes: u64,
    pub non_stack_writes: Vec<MemoryWriteRecord>,
    pub stub_hits: Vec<StubHit>,
}

impl CallOutcome {
    pub fn r0_i32(&self) -> i32 {
        self.r0 as i32
    }

    /// Reconstructs an AAPCS 64-bit integer return value from `r0:r1` (little-endian).
    pub fn r0_r1_u64(&self) -> u64 {
        u64::from(self.r0) | (u64::from(self.r1) << 32)
    }

    pub fn s0_f32(&self) -> f32 {
        f32::from_bits(self.s0_bits)
    }

    pub fn d0_f64(&self) -> f64 {
        f64::from_bits(self.d0_bits)
    }
}

#[derive(Default)]
struct HookState {
    active: bool,
    max_instructions: u64,
    instructions_executed: u64,
    last_pc: u32,
    sp_entry: u32,
    stack_writes: u64,
    non_stack_writes: Vec<MemoryWriteRecord>,
    stub_hits: Vec<StubHit>,
    stubs: BTreeMap<u32, RegisteredStub>,
    heap_cursor: u32,
    watchdog_tripped: Option<u32>,
    mem_fault: Option<(u32, u32, u32, MemoryFaultKind)>,
    insn_fault: Option<(u32, String)>,
}

/// Deterministic MMIO register stub descriptor mapped via Unicorn MMIO hooks.
pub struct MmioStub {
    pub base_va: u32,
    pub size: u32,
    pub on_read: Box<dyn FnMut(u32, usize) -> u64>,
    pub on_write: Box<dyn FnMut(u32, usize, u64)>,
}

/// Unicorn Cortex-A7 ARM32 + VFPv4/NEON harness bound to a single (stock or
/// overlay-patched) [`A7RtosImage`].
pub struct RtosHarness {
    uc: Unicorn<'static, Rc<RefCell<HookState>>>,
    state: Rc<RefCell<HookState>>,
    image: A7RtosImage,
    scratch_cursor: u32,
    cpacr_enabled: u32,
    fpexc_enabled: u32,
    last_uc_err: Option<String>,
}

impl RtosHarness {
    /// Maps `image` into a fresh Cortex-A7 Unicorn instance, enables VFPv4 and
    /// NEON (`CPACR.cp10/cp11 = 0b11`, `FPEXC.EN = 1`), enforces `R+X` on
    /// `.text` and `R` on `.rodata`, initializes `.data`/`.bss` and isolated
    /// stack/scratch/heap/hook/trampoline arenas, and attaches fail-closed traps.
    pub fn new(image: A7RtosImage) -> Result<Self, EmuError> {
        Self::new_with_fpu(image, true)
    }

    /// Maps `image` into a fresh Cortex-A7 Unicorn instance with `CPACR`
    /// `CP10`/`CP11` VFP/NEON strictly disabled (`0b00`) and `FPEXC.EN = 0`,
    /// so any stray guest VFP or NEON instruction immediately faults.
    pub fn new_fpu_disabled(image: A7RtosImage) -> Result<Self, EmuError> {
        Self::new_with_fpu(image, false)
    }

    fn new_with_fpu(image: A7RtosImage, enable_fpu: bool) -> Result<Self, EmuError> {
        let state = Rc::new(RefCell::new(HookState {
            heap_cursor: HEAP_BASE_VA,
            ..HookState::default()
        }));

        let mut uc = Unicorn::new_with_data(
            Arch::ARM,
            Mode::ARM | Mode::LITTLE_ENDIAN,
            Rc::clone(&state),
        )
        .map_err(|e| EmuError::Setup {
            detail: format!("Unicorn::new_with_data: {e:?}"),
        })?;

        uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .map_err(|e| EmuError::Setup {
                detail: format!("ctl_set_cpu_model(CORTEX_A7): {e:?}"),
            })?;

        map_rtos_segments(&mut uc, &image)?;
        map_isolated_arenas(&mut uc)?;
        let (cpacr_enabled, fpexc_enabled) = if enable_fpu {
            enable_vfpv4_and_neon(&mut uc)?
        } else {
            disable_vfpv4_and_neon(&mut uc)?
        };
        install_hooks(&mut uc)?;

        Ok(Self {
            uc,
            state,
            image,
            scratch_cursor: SCRATCH_BASE_VA,
            cpacr_enabled,
            fpexc_enabled,
            last_uc_err: None,
        })
    }

    pub fn image(&self) -> &A7RtosImage {
        &self.image
    }

    /// Verified post-init `(CPACR, FPEXC)` coprocessor register values.
    pub fn vfp_neon_control_regs(&self) -> (u32, u32) {
        (self.cpacr_enabled, self.fpexc_enabled)
    }

    /// Raw Unicorn `uc_error` variant name returned by the most recent
    /// `emu_start` call (e.g. `Some("WRITE_PROT")` for `UC_ERR_WRITE_PROT`).
    pub fn last_raw_uc_error(&self) -> Option<&str> {
        self.last_uc_err.as_deref()
    }

    /// Returns `(read, write, exec)` Unicorn page permissions covering `va`,
    /// or `None` if `va` is unmapped.
    pub fn region_prot(&self, va: u32) -> Result<Option<(bool, bool, bool)>, EmuError> {
        let regions = self.uc.mem_regions().map_err(|e| EmuError::Engine {
            op: "mem_regions",
            detail: format!("{e:?}"),
        })?;
        let target = u64::from(va);
        Ok(regions
            .into_iter()
            .find(|r| r.begin <= target && target <= r.end)
            .map(|r| {
                (
                    (r.perms & Prot::READ.0) != 0,
                    (r.perms & Prot::WRITE.0) != 0,
                    (r.perms & Prot::EXEC.0) != 0,
                )
            }))
    }

    /// Maps a page-aligned guest region strictly `PROT_READ | PROT_EXEC`
    /// (`AP=6` RO, zero `PROT_WRITE`) and loads `init` bytes at `base_va`.
    pub fn map_rx_region(&mut self, base_va: u32, size: u32, init: &[u8]) -> Result<(), EmuError> {
        if !base_va.is_multiple_of(PAGE_SIZE) || size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Err(EmuError::Setup {
                detail: format!("RX region [{base_va:#010x}, +{size:#x}) must be 4 KiB aligned"),
            });
        }
        if init.len() > size as usize {
            return Err(EmuError::Setup {
                detail: format!(
                    "RX region init ({} B) exceeds mapped size ({size} B)",
                    init.len()
                ),
            });
        }
        self.uc
            .mem_map(u64::from(base_va), u64::from(size), Prot::READ | Prot::EXEC)
            .map_err(|e| EmuError::Engine {
                op: "mem_map(rx)",
                detail: format!("{base_va:#010x}+{size:#x}: {e:?}"),
            })?;
        if !init.is_empty() {
            self.write_bytes(base_va, init)?;
        }
        Ok(())
    }

    /// Maps a page-aligned zeroed guest DRAM region strictly `PROT_READ | PROT_WRITE`
    /// (zero `PROT_EXEC`).
    pub fn map_rw_region(&mut self, base_va: u32, size: u32) -> Result<(), EmuError> {
        if !base_va.is_multiple_of(PAGE_SIZE) || size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Err(EmuError::Setup {
                detail: format!("RW region [{base_va:#010x}, +{size:#x}) must be 4 KiB aligned"),
            });
        }
        self.uc
            .mem_map(
                u64::from(base_va),
                u64::from(size),
                Prot::READ | Prot::WRITE,
            )
            .map_err(|e| EmuError::Engine {
                op: "mem_map(rw)",
                detail: format!("{base_va:#010x}+{size:#x}: {e:?}"),
            })
    }

    /// Registers or replaces an explicit RTOS boundary stub at `func_va`
    /// (bit 0 stripped so both ARM and Thumb symbols match cleanly).
    pub fn register_stub(&mut self, func_va: u32, name: impl Into<String>, action: StubAction) {
        self.state.borrow_mut().stubs.insert(
            func_va & !1,
            RegisteredStub {
                name: name.into(),
                action,
            },
        );
    }

    /// Removes a previously registered RTOS stub at `func_va`.
    pub fn remove_stub(&mut self, func_va: u32) {
        self.state.borrow_mut().stubs.remove(&(func_va & !1));
    }

    /// Maps an explicit deterministic MMIO register window (page-aligned).
    /// All other peripheral addresses remain unmapped and fail closed.
    pub fn register_mmio_stub(&mut self, stub: MmioStub) -> Result<(), EmuError> {
        if !stub.base_va.is_multiple_of(PAGE_SIZE)
            || stub.size == 0
            || !stub.size.is_multiple_of(PAGE_SIZE)
        {
            return Err(EmuError::Setup {
                detail: format!(
                    "MMIO stub [{:#010x}, +{:#x}) must be 4 KiB page-aligned",
                    stub.base_va, stub.size
                ),
            });
        }
        let MmioStub {
            base_va,
            size,
            mut on_read,
            mut on_write,
        } = stub;
        self.uc
            .mmio_map(
                u64::from(base_va),
                u64::from(size),
                Some(
                    move |_uc: &mut Unicorn<'_, Rc<RefCell<HookState>>>, offset: u64, sz: usize| {
                        (on_read)(base_va.wrapping_add(offset as u32), sz)
                    },
                ),
                Some(
                    move |_uc: &mut Unicorn<'_, Rc<RefCell<HookState>>>,
                          offset: u64,
                          sz: usize,
                          value: u64| {
                        (on_write)(base_va.wrapping_add(offset as u32), sz, value);
                    },
                ),
            )
            .map_err(|e| EmuError::Engine {
                op: "mmio_map",
                detail: format!("{e:?}"),
            })
    }

    /// Resets the scratch and heap bump cursors (zeroing used scratch bytes) for
    /// deterministic, allocation-free repeated trials.
    pub fn reset_scratch(&mut self) -> Result<(), EmuError> {
        let used = self.scratch_cursor - SCRATCH_BASE_VA;
        if used > 0 {
            let zeros = vec![0u8; used as usize];
            self.write_bytes(SCRATCH_BASE_VA, &zeros)?;
            self.scratch_cursor = SCRATCH_BASE_VA;
        }
        let heap_used = self.state.borrow().heap_cursor - HEAP_BASE_VA;
        if heap_used > 0 {
            let zeros = vec![0u8; heap_used as usize];
            self.write_bytes(HEAP_BASE_VA, &zeros)?;
            self.state.borrow_mut().heap_cursor = HEAP_BASE_VA;
        }
        Ok(())
    }

    /// Restores the initialized `.data` segment at `layout.data_vma_va` from its
    /// immutable `.rodata` LMA snapshot (used between stateful runtime model-ID
    /// calls; use [`RtosHarness::write_bytes`] or zero-fill for `.bss` words).
    pub fn reset_data_segment(&mut self) -> Result<(), EmuError> {
        let layout = &self.image.layout;
        if layout.data_size > 0 {
            let init = self
                .image
                .slice_va(layout.data_lma_va, layout.data_size as usize)
                .ok_or_else(|| EmuError::Setup {
                    detail: "data_lma_va out of image bounds".into(),
                })?
                .to_vec();
            self.write_bytes(layout.data_vma_va, &init)?;
        }
        Ok(())
    }

    /// Bump-allocates `size` zeroed bytes with `align`-byte alignment inside the
    /// isolated scratch arena.
    pub fn alloc_scratch(&mut self, size: u32, align: u32) -> Result<AddrRange, EmuError> {
        let align = align.max(4);
        assert!(align.is_power_of_two());
        let alloc_size = size.max(4);
        let mask = align - 1;
        let aligned = self
            .scratch_cursor
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(EmuError::ScratchExhausted {
                requested: alloc_size,
                align,
                remaining: 0,
            })?;
        let limit = SCRATCH_BASE_VA + SCRATCH_SIZE;
        let end = aligned
            .checked_add(alloc_size)
            .filter(|&e| e <= limit)
            .ok_or(EmuError::ScratchExhausted {
                requested: alloc_size,
                align,
                remaining: limit.saturating_sub(self.scratch_cursor),
            })?;
        let zeros = vec![0u8; alloc_size as usize];
        self.write_bytes(aligned, &zeros)?;
        self.scratch_cursor = end;
        Ok(AddrRange::new(aligned, end))
    }

    /// Allocates and populates a scratch buffer from `data`.
    pub fn alloc_scratch_init(&mut self, data: &[u8], align: u32) -> Result<AddrRange, EmuError> {
        let range = self.alloc_scratch(data.len() as u32, align)?;
        if !data.is_empty() {
            self.write_bytes(range.start, data)?;
        }
        Ok(range)
    }

    /// Allocates and populates a 16-bit little-endian waveform buffer with an
    /// 8-lane (16-byte) zeroed NEON tail pad so stock masked tail `vld1.16`
    /// loads stay strictly in bounds.
    pub fn alloc_u16_waveform(&mut self, samples: &[u16]) -> Result<AddrRange, EmuError> {
        let mut raw = Vec::with_capacity((samples.len() + 8) * 2);
        for &s in samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        raw.resize((samples.len() + 8) * 2, 0);
        self.alloc_scratch_init(&raw, 16)
    }

    pub fn write_bytes(&mut self, va: u32, data: &[u8]) -> Result<(), EmuError> {
        self.uc
            .mem_write(u64::from(va), data)
            .map_err(|e| EmuError::Engine {
                op: "mem_write",
                detail: format!("va={va:#010x} len={}: {e:?}", data.len()),
            })
    }

    pub fn write_u32(&mut self, va: u32, val: u32) -> Result<(), EmuError> {
        self.write_bytes(va, &val.to_le_bytes())
    }

    pub fn write_u16(&mut self, va: u32, val: u16) -> Result<(), EmuError> {
        self.write_bytes(va, &val.to_le_bytes())
    }

    pub fn write_u8(&mut self, va: u32, val: u8) -> Result<(), EmuError> {
        self.write_bytes(va, &[val])
    }

    pub fn write_f32(&mut self, va: u32, val: f32) -> Result<(), EmuError> {
        self.write_bytes(va, &val.to_le_bytes())
    }

    pub fn read_bytes(&self, va: u32, len: usize) -> Result<Vec<u8>, EmuError> {
        self.uc
            .mem_read_as_vec(u64::from(va), len)
            .map_err(|e| EmuError::Engine {
                op: "mem_read",
                detail: format!("va={va:#010x} len={len}: {e:?}"),
            })
    }

    pub fn read_array<const N: usize>(&self, va: u32) -> Result<[u8; N], EmuError> {
        let mut buf = [0u8; N];
        self.uc
            .mem_read(u64::from(va), &mut buf)
            .map_err(|e| EmuError::Engine {
                op: "mem_read",
                detail: format!("va={va:#010x} len={N}: {e:?}"),
            })?;
        Ok(buf)
    }

    pub fn read_u32(&self, va: u32) -> Result<u32, EmuError> {
        Ok(u32::from_le_bytes(self.read_array::<4>(va)?))
    }

    pub fn read_u16(&self, va: u32) -> Result<u16, EmuError> {
        Ok(u16::from_le_bytes(self.read_array::<2>(va)?))
    }

    pub fn read_u8(&self, va: u32) -> Result<u8, EmuError> {
        Ok(self.read_array::<1>(va)?[0])
    }

    /// Executes one AAPCS ARM32 or Thumb-2 (`entry_va | 1`) call under full
    /// watchdog, memory-protection, write-allowlist, stack-redzone, and
    /// callee-saved GPR + VFP/NEON register verification.
    pub fn call(&mut self, spec: &CallSpec) -> Result<CallOutcome, EmuError> {
        let is_thumb = (spec.entry_va & 1) != 0;
        if !is_thumb && !spec.entry_va.is_multiple_of(4) {
            return Err(EmuError::MisalignedEntry {
                entry: spec.entry_va,
            });
        }

        // Compute 8-byte-aligned entry SP and validate it stays strictly above the
        // lower stack redzone (with a 4 KiB minimum frame reserve).
        let min_entry_sp = STACK_BASE_VA + REDZONE_BYTES + PAGE_SIZE;
        let max_stack_arg_bytes = CALLER_SP_VA - min_entry_sp;
        let raw_arg_bytes = u32::try_from(spec.stack_args.len())
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EmuError::InvalidCallSpec {
                detail: format!("stack_args count {} overflows u32", spec.stack_args.len()),
            })?;
        let aligned_arg_bytes = raw_arg_bytes
            .checked_add(7)
            .map(|b| b & !7)
            .filter(|&b| b <= max_stack_arg_bytes)
            .ok_or_else(|| EmuError::InvalidCallSpec {
                detail: format!(
                    "stack_args require {raw_arg_bytes} B, exceeding usable stack budget {max_stack_arg_bytes} B"
                ),
            })?;
        let sp_entry = CALLER_SP_VA - aligned_arg_bytes;
        for (i, &word) in spec.stack_args.iter().enumerate() {
            self.write_u32(sp_entry + (i as u32) * 4, word)?;
        }
        if aligned_arg_bytes > raw_arg_bytes {
            self.write_u32(sp_entry + raw_arg_bytes, 0xdead_0ad0)?;
        }

        // Seed both upper (above caller frame) and lower (stack floor) guard redzones.
        self.seed_stack_redzones()?;

        // Seed AAPCS argument, scratch, callee-saved GPR, and VFP/NEON registers.
        self.write_reg(RegisterARM::R0, u64::from(spec.args[0]))?;
        self.write_reg(RegisterARM::R1, u64::from(spec.args[1]))?;
        self.write_reg(RegisterARM::R2, u64::from(spec.args[2]))?;
        self.write_reg(RegisterARM::R3, u64::from(spec.args[3]))?;
        self.write_reg(RegisterARM::R12, 0x1212_0012)?;
        self.write_reg(RegisterARM::SP, u64::from(sp_entry))?;
        self.write_reg(RegisterARM::LR, u64::from(RETURN_TRAMPOLINE_VA))?;
        self.write_reg(RegisterARM::FPSCR, 0)?;

        for ((_, reg), &sentinel) in CALLEE_SAVED_GPRS
            .iter()
            .zip(CALLEE_SAVED_GPR_SENTINELS.iter())
        {
            self.write_reg(*reg, u64::from(sentinel))?;
        }
        for ((_, reg), &sentinel) in CALLEE_SAVED_VFPS
            .iter()
            .zip(CALLEE_SAVED_VFP_SENTINELS.iter())
        {
            self.write_reg(*reg, sentinel)?;
        }

        // Pack `s0..s3` into `d0` and `d1` (little-endian IEEE-754 pairs).
        let d0_in =
            u64::from(spec.s_args[0].to_bits()) | (u64::from(spec.s_args[1].to_bits()) << 32);
        let d1_in =
            u64::from(spec.s_args[2].to_bits()) | (u64::from(spec.s_args[3].to_bits()) << 32);
        self.write_reg(RegisterARM::D0, d0_in)?;
        self.write_reg(RegisterARM::D1, d1_in)?;

        // Normalize CPSR flags/IT/J and capture invariant mode/mask/endian/IT/J bits
        // (with T=0 as expected upon returning to the ARM-state RETURN_TRAMPOLINE_VA).
        let cpsr_before = (self.read_reg(RegisterARM::CPSR)? as u32) & !CPSR_ENTRY_CLEAR_MASK;
        self.write_reg(RegisterARM::CPSR, u64::from(cpsr_before))?;
        let expected_cpsr_inv = cpsr_before & CPSR_INVARIANT_MASK;

        {
            let mut st = self.state.borrow_mut();
            st.active = true;
            st.max_instructions = spec.max_instructions;
            st.instructions_executed = 0;
            st.last_pc = spec.entry_va & !1;
            st.sp_entry = sp_entry;
            st.stack_writes = 0;
            st.non_stack_writes.clear();
            st.stub_hits.clear();
            st.watchdog_tripped = None;
            st.mem_fault = None;
            st.insn_fault = None;
        }

        let run_res = self.uc.emu_start(
            u64::from(spec.entry_va),
            u64::from(RETURN_TRAMPOLINE_VA),
            0,
            0,
        );
        self.last_uc_err = run_res.as_ref().err().map(|e| format!("{e:?}"));

        let (
            instructions_executed,
            stack_writes,
            non_stack_writes,
            stub_hits,
            watchdog_tripped,
            mem_fault,
            insn_fault,
        ) = {
            let mut st = self.state.borrow_mut();
            st.active = false;
            (
                st.instructions_executed,
                st.stack_writes,
                std::mem::take(&mut st.non_stack_writes),
                std::mem::take(&mut st.stub_hits),
                st.watchdog_tripped.take(),
                st.mem_fault.take(),
                st.insn_fault.take(),
            )
        };

        // Prioritize structured trap diagnostics recorded by our fail-closed hooks.
        if let Some((pc, addr, size, kind)) = mem_fault {
            return Err(EmuError::IllegalMemoryAccess {
                pc,
                addr,
                size,
                kind,
            });
        }
        if let Some((pc, reason)) = insn_fault {
            return Err(EmuError::InvalidInstruction { pc, reason });
        }
        if let Some(last_pc) = watchdog_tripped {
            return Err(EmuError::InstructionBudgetExceeded {
                max_instructions: spec.max_instructions,
                last_pc,
            });
        }
        if let Err(uc_err) = run_res {
            let pc = self.read_reg(RegisterARM::PC).unwrap_or(0) as u32;
            return Err(EmuError::Engine {
                op: "emu_start",
                detail: format!("{uc_err:?} at pc={pc:#010x}"),
            });
        }

        let stop_pc = self.read_reg(RegisterARM::PC)? as u32;
        if stop_pc != RETURN_TRAMPOLINE_VA {
            return Err(EmuError::UnexpectedStopPc {
                expected: RETURN_TRAMPOLINE_VA,
                actual: stop_pc,
            });
        }

        // Verify stack guard redzones FIRST (so an above-SP or below-floor write
        // surfaces specifically as StackRedzoneClobbered).
        self.verify_stack_redzones()?;

        // Verify SP & CPSR invariants.
        let sp_after = self.read_reg(RegisterARM::SP)? as u32;
        if sp_after != sp_entry {
            return Err(EmuError::StackPointerMismatch {
                expected: sp_entry,
                actual: sp_after,
            });
        }
        let cpsr_after = self.read_reg(RegisterARM::CPSR)? as u32;
        if (cpsr_after & CPSR_INVARIANT_MASK) != expected_cpsr_inv {
            return Err(EmuError::CpsrInvariantViolated {
                expected: expected_cpsr_inv,
                actual: cpsr_after & CPSR_INVARIANT_MASK,
                mask: CPSR_INVARIANT_MASK,
            });
        }

        // Verify 0-bit clobber across all AAPCS callee-saved GPRs (`r4..r11`) and
        // VFPv4/NEON registers (`d8..d15`).
        for (&(name, reg), &expected) in CALLEE_SAVED_GPRS
            .iter()
            .zip(CALLEE_SAVED_GPR_SENTINELS.iter())
        {
            let actual = u64::from(self.read_reg(reg)? as u32);
            if actual != u64::from(expected) {
                return Err(EmuError::CalleeSavedClobbered {
                    reg: name,
                    expected: u64::from(expected),
                    actual,
                });
            }
        }
        for (&(name, reg), &expected) in CALLEE_SAVED_VFPS
            .iter()
            .zip(CALLEE_SAVED_VFP_SENTINELS.iter())
        {
            let actual = self.read_reg(reg)?;
            if actual != expected {
                return Err(EmuError::CalleeSavedClobbered {
                    reg: name,
                    expected,
                    actual,
                });
            }
        }

        // Audit every non-stack write against the caller's explicit allowlist.
        for w in &non_stack_writes {
            let Some(w_range) = AddrRange::from_start_len(w.addr, w.size.max(1)) else {
                return Err(EmuError::UnexpectedMemoryWrite {
                    pc: w.pc,
                    addr: w.addr,
                    size: w.size,
                });
            };
            if !is_range_covered(w_range, &spec.allowed_write_ranges) {
                return Err(EmuError::UnexpectedMemoryWrite {
                    pc: w.pc,
                    addr: w.addr,
                    size: w.size,
                });
            }
        }

        let r0 = self.read_reg(RegisterARM::R0)? as u32;
        let r1 = self.read_reg(RegisterARM::R1)? as u32;
        let d0_bits = self.read_reg(RegisterARM::D0)?;
        let s0_bits = d0_bits as u32;

        Ok(CallOutcome {
            r0,
            r1,
            s0_bits,
            d0_bits,
            instructions_executed,
            stack_writes,
            non_stack_writes,
            stub_hits,
        })
    }

    fn seed_stack_redzones(&mut self) -> Result<(), EmuError> {
        let mut above = [0u8; REDZONE_BYTES as usize];
        let mut below = [0u8; REDZONE_BYTES as usize];
        let words = (REDZONE_BYTES / 4) as usize;
        for i in 0..words {
            above[i * 4..(i + 1) * 4].copy_from_slice(&above_redzone_word(i as u32).to_le_bytes());
            below[i * 4..(i + 1) * 4].copy_from_slice(&below_redzone_word(i as u32).to_le_bytes());
        }
        self.write_bytes(CALLER_SP_VA, &above)?;
        self.write_bytes(STACK_BASE_VA, &below)?;
        Ok(())
    }

    fn verify_stack_redzones(&self) -> Result<(), EmuError> {
        let above = self.read_array::<{ REDZONE_BYTES as usize }>(CALLER_SP_VA)?;
        let below = self.read_array::<{ REDZONE_BYTES as usize }>(STACK_BASE_VA)?;
        let words = (REDZONE_BYTES / 4) as usize;
        for i in 0..words {
            let exp_a = above_redzone_word(i as u32);
            let got_a = u32::from_le_bytes([
                above[i * 4],
                above[i * 4 + 1],
                above[i * 4 + 2],
                above[i * 4 + 3],
            ]);
            if got_a != exp_a {
                return Err(EmuError::StackRedzoneClobbered {
                    zone: RedzoneZone::AboveCallerSp,
                    addr: CALLER_SP_VA + (i as u32) * 4,
                    expected: exp_a,
                    actual: got_a,
                });
            }
            let exp_b = below_redzone_word(i as u32);
            let got_b = u32::from_le_bytes([
                below[i * 4],
                below[i * 4 + 1],
                below[i * 4 + 2],
                below[i * 4 + 3],
            ]);
            if got_b != exp_b {
                return Err(EmuError::StackRedzoneClobbered {
                    zone: RedzoneZone::BelowStackFloor,
                    addr: STACK_BASE_VA + (i as u32) * 4,
                    expected: exp_b,
                    actual: got_b,
                });
            }
        }
        Ok(())
    }

    fn write_reg(&mut self, reg: RegisterARM, val: u64) -> Result<(), EmuError> {
        self.uc.reg_write(reg, val).map_err(|e| EmuError::Engine {
            op: "reg_write",
            detail: format!("{reg:?}: {e:?}"),
        })
    }

    fn read_reg(&self, reg: RegisterARM) -> Result<u64, EmuError> {
        self.uc.reg_read(reg).map_err(|e| EmuError::Engine {
            op: "reg_read",
            detail: format!("{reg:?}: {e:?}"),
        })
    }
}

const fn above_redzone_word(idx: u32) -> u32 {
    0xa5c3_5a3c ^ idx.wrapping_mul(0x9e37_79b1)
}

const fn below_redzone_word(idx: u32) -> u32 {
    0xc3a5_3c5a ^ idx.wrapping_mul(0x85eb_ca6b)
}

fn is_range_covered(target: AddrRange, allowed: &[AddrRange]) -> bool {
    let mut cur = target.start;
    while cur < target.end {
        let Some(step_end) = allowed
            .iter()
            .filter(|r| r.contains_addr(cur))
            .map(|r| r.end)
            .max()
        else {
            return false;
        };
        cur = step_end;
    }
    true
}

/// Enables ARMv7-A Cortex-A7 Non-Secure EL3 `NSACR.{CP11,CP10}` (`p15, 0, c1,
/// c1, 2` = `0x0c00`, clearing `NSASEDIS`/`NSD32DIS`), then enables CP10/CP11
/// full access + 32 D-registers + Advanced SIMD (NEON) in `CPACR` (`p15, 0, c1,
/// c0, 2`), synchronizes with `ISB`, sets `FPEXC.EN` (bit 30), executes a live
/// 128-bit NEON `vorr q0, q0, q0`, and returns verified `(CPACR, FPEXC)`.
fn enable_vfpv4_and_neon<D>(uc: &mut Unicorn<'_, D>) -> Result<(u32, u32), EmuError> {
    // Cortex-A7 implements ARMv7 Security Extensions (EL3): NSACR.{CP11,CP10}
    // resets to 0 in Unicorn 2.1.5, causing Non-Secure CPACR.{CP11,CP10} to be
    // RAZ/WI until EL3 grants CP10/CP11 (matching stock BOOT handoff to A7RTOS).
    for sec in [0u32, 1u32] {
        let nsacr = RegisterARMCP {
            cp: 15,
            is64: 0,
            sec,
            crn: 1,
            crm: 1,
            opc1: 0,
            opc2: 2,
            val: 0x0000_0c00, // CP10=1, CP11=1, NSD32DIS=0, NSASEDIS=0
        };
        let _ = uc.reg_write_arm_coproc(&nsacr);
    }

    // Run in Supervisor mode (0x13) on the already-mapped trampoline page
    // (`RETURN_TRAMPOLINE_VA + 0x100`) before user hooks are attached.
    let boot_va = u64::from(RETURN_TRAMPOLINE_VA + 0x100);
    let stub_insns: [u32; 10] = [
        0xee11_0f50, // mrc  p15, 0, r0, c1, c0, 2   ; read active CPACR
        0xe380_060f, // orr  r0, r0, #0x00f00000     ; cp10=0b11, cp11=0b11
        0xe3c0_0103, // bic  r0, r0, #0xc0000000     ; clear ASEDIS & D32DIS
        0xee01_0f50, // mcr  p15, 0, r0, c1, c0, 2   ; write active CPACR
        0xf57f_f06f, // isb  sy                      ; synchronize coprocessor gate
        0xee11_0f50, // mrc  p15, 0, r0, c1, c0, 2   ; verify CPACR -> r0
        0xe3a0_1101, // mov  r1, #0x40000000         ; FPEXC.EN
        0xeee8_1a10, // vmsr fpexc, r1               ; enable VFPv4 + NEON
        0xeef8_1a10, // vmrs r1, fpexc               ; verify FPEXC -> r1
        0xf220_0150, // vorr q0, q0, q0              ; live 128-bit NEON smoke op
    ];
    let mut stub_bytes = [0u8; 40];
    for (i, insn) in stub_insns.iter().enumerate() {
        stub_bytes[i * 4..(i + 1) * 4].copy_from_slice(&insn.to_le_bytes());
    }
    uc.mem_write(boot_va, &stub_bytes)
        .map_err(|e| EmuError::Setup {
            detail: format!("write VFP/NEON init stub: {e:?}"),
        })?;
    uc.reg_write(RegisterARM::CPSR, 0x0000_01d3) // ARM Supervisor mode, IRQ/FIQ masked
        .map_err(|e| EmuError::Setup {
            detail: format!("set SVC CPSR: {e:?}"),
        })?;
    let boot_end = boot_va + stub_bytes.len() as u64;
    uc.emu_start(boot_va, boot_end, 0, stub_insns.len())
        .map_err(|e| EmuError::Setup {
            detail: format!("execute VFPv4/NEON init stub: {e:?}"),
        })?;
    // Scrub boot stub after init.
    let _ = uc.mem_write(boot_va, &[0u8; 40]);

    let cpacr_verify = uc.reg_read(RegisterARM::R0).map_err(|e| EmuError::Setup {
        detail: format!("read verified CPACR: {e:?}"),
    })? as u32;
    let fpexc_verify = uc.reg_read(RegisterARM::R1).map_err(|e| EmuError::Setup {
        detail: format!("read verified FPEXC: {e:?}"),
    })? as u32;
    let _ = uc.reg_write(RegisterARM::FPSCR, 0);

    if (cpacr_verify & 0x00f0_0000) != 0x00f0_0000 || (fpexc_verify & (1 << 30)) == 0 {
        return Err(EmuError::Setup {
            detail: format!(
                "VFPv4/NEON enable verification failed: CPACR={cpacr_verify:#010x}, FPEXC={fpexc_verify:#010x}"
            ),
        });
    }
    Ok((cpacr_verify, fpexc_verify))
}

/// Leaves ARMv7-A Cortex-A7 `NSACR.{CP11,CP10}` and `CPACR.{CP11,CP10}` strictly
/// cleared (`0b00`) and `FPEXC.EN = 0` in Supervisor mode (`0x1d3`), verifying
/// via a live `MRC`/`MCR`/`ISB` sequence that VFPv4 and NEON remain disabled so
/// any stray guest floating-point or SIMD instruction traps immediately.
fn disable_vfpv4_and_neon<D>(uc: &mut Unicorn<'_, D>) -> Result<(u32, u32), EmuError> {
    for sec in [0u32, 1u32] {
        let nsacr = RegisterARMCP {
            cp: 15,
            is64: 0,
            sec,
            crn: 1,
            crm: 1,
            opc1: 0,
            opc2: 2,
            val: 0,
        };
        let _ = uc.reg_write_arm_coproc(&nsacr);
    }

    let boot_va = u64::from(RETURN_TRAMPOLINE_VA + 0x100);
    let stub_insns: [u32; 5] = [
        0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2 ; read active CPACR
        0xe3c0_060f, // bic r0, r0, #0x00f00000   ; cp10=0b00, cp11=0b00
        0xee01_0f50, // mcr p15, 0, r0, c1, c0, 2 ; write active CPACR
        0xf57f_f06f, // isb sy                    ; synchronize coprocessor gate
        0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2 ; verify CPACR -> r0
    ];
    let mut stub_bytes = [0u8; 20];
    for (i, insn) in stub_insns.iter().enumerate() {
        stub_bytes[i * 4..(i + 1) * 4].copy_from_slice(&insn.to_le_bytes());
    }
    uc.mem_write(boot_va, &stub_bytes)
        .map_err(|e| EmuError::Setup {
            detail: format!("write FPU-off init stub: {e:?}"),
        })?;
    uc.reg_write(RegisterARM::CPSR, 0x0000_01d3)
        .map_err(|e| EmuError::Setup {
            detail: format!("set SVC CPSR: {e:?}"),
        })?;
    let boot_end = boot_va + stub_bytes.len() as u64;
    uc.emu_start(boot_va, boot_end, 0, stub_insns.len())
        .map_err(|e| EmuError::Setup {
            detail: format!("execute FPU-off init stub: {e:?}"),
        })?;
    let _ = uc.mem_write(boot_va, &[0u8; 20]);

    let cpacr_verify = uc.reg_read(RegisterARM::R0).map_err(|e| EmuError::Setup {
        detail: format!("read verified CPACR: {e:?}"),
    })? as u32;
    let fpexc_verify = uc
        .reg_read(RegisterARM::FPEXC)
        .map_err(|e| EmuError::Setup {
            detail: format!("read verified FPEXC: {e:?}"),
        })? as u32;
    if (cpacr_verify & 0x00f0_0000) != 0 || (fpexc_verify & (1 << 30)) != 0 {
        return Err(EmuError::Setup {
            detail: format!(
                "VFPv4/NEON disable verification failed: CPACR={cpacr_verify:#010x}, FPEXC={fpexc_verify:#010x}"
            ),
        });
    }
    Ok((cpacr_verify, fpexc_verify))
}

fn map_rtos_segments<D>(uc: &mut Unicorn<'_, D>, image: &A7RtosImage) -> Result<(), EmuError> {
    let layout = &image.layout;
    if !layout.base_va.is_multiple_of(PAGE_SIZE) || !layout.text_end_va.is_multiple_of(PAGE_SIZE) {
        return Err(EmuError::Setup {
            detail: "A7RTOS base_va and text_end_va must be 4 KiB page-aligned".into(),
        });
    }
    let raw = image.bytes();
    if layout.image_size == 0 || raw.len() != layout.image_size as usize {
        return Err(EmuError::Setup {
            detail: format!(
                "A7RTOS image_size {:#x} invalid or mismatches buffer len {:#x}",
                layout.image_size,
                raw.len()
            ),
        });
    }
    if layout.text_end_va <= layout.base_va {
        return Err(EmuError::Setup {
            detail: format!(
                "A7RTOS text_end_va {:#010x} must exceed base_va {:#010x}",
                layout.text_end_va, layout.base_va
            ),
        });
    }
    let text_size = layout.text_end_va - layout.base_va;
    if text_size > layout.image_size {
        return Err(EmuError::Setup {
            detail: format!(
                "A7RTOS .text size {text_size:#x} exceeds image_size {:#x}",
                layout.image_size
            ),
        });
    }
    let img_end = layout
        .base_va
        .checked_add(layout.image_size)
        .ok_or_else(|| EmuError::Setup {
            detail: "A7RTOS base_va + image_size overflows 32-bit address space".into(),
        })?;

    // 1. `.text` (including verified code caves): strictly READ | EXEC (0 WRITE).
    uc.mem_map(
        u64::from(layout.base_va),
        u64::from(text_size),
        Prot::READ | Prot::EXEC,
    )
    .map_err(|e| EmuError::Setup {
        detail: format!("map .text: {e:?}"),
    })?;
    uc.mem_write(u64::from(layout.base_va), &raw[..text_size as usize])
        .map_err(|e| EmuError::Setup {
            detail: format!("load .text: {e:?}"),
        })?;

    // 2. `.rodata` + `.data` LMA image: strictly READ (0 WRITE, 0 EXEC).
    if img_end > layout.text_end_va {
        let ro_size = page_align_up(img_end - layout.text_end_va);
        uc.mem_map(
            u64::from(layout.text_end_va),
            u64::from(ro_size),
            Prot::READ,
        )
        .map_err(|e| EmuError::Setup {
            detail: format!("map .rodata: {e:?}"),
        })?;
        uc.mem_write(u64::from(layout.text_end_va), &raw[text_size as usize..])
            .map_err(|e| EmuError::Setup {
                detail: format!("load .rodata: {e:?}"),
            })?;
    }

    // 3. Initialized `.data` (copied from LMA) + zero-initialized `.bss`: READ | WRITE (0 EXEC).
    let rw_end = match (layout.data_size > 0, layout.bss_range) {
        (_, Some(bss)) => Some(bss.end),
        (true, None) => Some(
            layout
                .data_vma_va
                .checked_add(layout.data_size)
                .ok_or_else(|| EmuError::Setup {
                    detail: "A7RTOS data_vma_va + data_size overflows u32".into(),
                })?,
        ),
        (false, None) => None,
    };
    if let Some(end) = rw_end {
        if !layout.data_vma_va.is_multiple_of(PAGE_SIZE) || end <= layout.data_vma_va {
            return Err(EmuError::Setup {
                detail: format!(
                    "invalid A7RTOS .data/.bss range [{:#010x}, {end:#010x})",
                    layout.data_vma_va
                ),
            });
        }
        let rw_size = page_align_up(end - layout.data_vma_va);
        uc.mem_map(
            u64::from(layout.data_vma_va),
            u64::from(rw_size),
            Prot::READ | Prot::WRITE,
        )
        .map_err(|e| EmuError::Setup {
            detail: format!("map .data/.bss: {e:?}"),
        })?;
        if layout.data_size > 0 {
            let init = image
                .slice_va(layout.data_lma_va, layout.data_size as usize)
                .ok_or_else(|| EmuError::Setup {
                    detail: "data_lma_va out of image bounds".into(),
                })?;
            uc.mem_write(u64::from(layout.data_vma_va), init)
                .map_err(|e| EmuError::Setup {
                    detail: format!("init .data from LMA: {e:?}"),
                })?;
        }
    }
    Ok(())
}

fn map_isolated_arenas<D>(uc: &mut Unicorn<'_, D>) -> Result<(), EmuError> {
    for (name, base, size, prot) in [
        ("stack", STACK_BASE_VA, STACK_SIZE, Prot::READ | Prot::WRITE),
        (
            "scratch_and_hook_ram",
            SCRATCH_BASE_VA,
            SCRATCH_SIZE + HOOK_RAM_SIZE,
            Prot::READ | Prot::WRITE,
        ),
        (
            "gr4_af_rw",
            GR4_AF_RW_BASE_VA,
            GR4_AF_RW_SIZE,
            Prot::READ | Prot::WRITE,
        ),
        ("heap", HEAP_BASE_VA, HEAP_SIZE, Prot::READ | Prot::WRITE),
        (
            "return_trampoline",
            RETURN_TRAMPOLINE_VA,
            PAGE_SIZE,
            Prot::READ | Prot::EXEC,
        ),
    ] {
        uc.mem_map(u64::from(base), u64::from(size), prot)
            .map_err(|e| EmuError::Setup {
                detail: format!("map {name} @ {base:#010x}: {e:?}"),
            })?;
    }
    // ARM `nop` at return trampoline sentinel.
    uc.mem_write(
        u64::from(RETURN_TRAMPOLINE_VA),
        &0xe320_f000_u32.to_le_bytes(),
    )
    .map_err(|e| EmuError::Setup {
        detail: format!("init return_trampoline: {e:?}"),
    })?;
    Ok(())
}

fn install_hooks(uc: &mut Unicorn<'static, Rc<RefCell<HookState>>>) -> Result<(), EmuError> {
    // 1. Instruction counter, hard watchdog, and deterministic RTOS function stubs.
    uc.add_code_hook(1, 0, |uc, addr, _size| {
        let pc = addr as u32;
        if pc == RETURN_TRAMPOLINE_VA {
            let _ = uc.emu_stop();
            return;
        }

        let stub_opt = {
            let mut st = uc.get_data().borrow_mut();
            if !st.active {
                return;
            }
            st.last_pc = pc;
            if st.instructions_executed >= st.max_instructions {
                st.watchdog_tripped = Some(pc);
                drop(st);
                let _ = uc.emu_stop();
                return;
            }
            st.instructions_executed += 1;
            st.stubs.get(&pc).cloned()
        };

        if let Some(stub) = stub_opt {
            let r0 = uc.reg_read(RegisterARM::R0).unwrap_or(0) as u32;
            let r1 = uc.reg_read(RegisterARM::R1).unwrap_or(0) as u32;
            let r2 = uc.reg_read(RegisterARM::R2).unwrap_or(0) as u32;
            let r3 = uc.reg_read(RegisterARM::R3).unwrap_or(0) as u32;
            let lr = uc.reg_read(RegisterARM::LR).unwrap_or(0) as u32;

            let mut fault: Option<String> = None;
            let r0_out = match stub.action {
                StubAction::ReturnConst(val) => {
                    let _ = uc.reg_write(RegisterARM::R0, u64::from(val));
                    val
                }
                StubAction::ReturnVoid => r0,
                StubAction::BumpAlloc => {
                    let aligned_len = r0.max(4).checked_add(7).map(|n| n & !7);
                    let mut st = uc.get_data().borrow_mut();
                    let next = aligned_len.and_then(|len| st.heap_cursor.checked_add(len));
                    match next.filter(|&n| n <= HEAP_BASE_VA + HEAP_SIZE) {
                        Some(n) => {
                            let ptr = st.heap_cursor;
                            st.heap_cursor = n;
                            drop(st);
                            let _ = uc.reg_write(RegisterARM::R0, u64::from(ptr));
                            ptr
                        }
                        None => {
                            fault = Some(format!("BumpAlloc OOM requesting {r0} B"));
                            0
                        }
                    }
                }
                StubAction::Callback(cb) => {
                    let val = cb([r0, r1, r2, r3]);
                    let _ = uc.reg_write(RegisterARM::R0, u64::from(val));
                    val
                }
                StubAction::CallbackWithStack(cb) => {
                    let sp = uc.reg_read(RegisterARM::SP).unwrap_or(0);
                    let mut buf = [0u8; 4];
                    match uc.mem_read(sp, &mut buf) {
                        Ok(()) => {
                            let val = cb([r0, r1, r2, r3], u32::from_le_bytes(buf));
                            let _ = uc.reg_write(RegisterARM::R0, u64::from(val));
                            val
                        }
                        Err(e) => {
                            fault = Some(format!("stub stack arg read at sp={sp:#010x}: {e:?}"));
                            0
                        }
                    }
                }
            };

            {
                let mut st = uc.get_data().borrow_mut();
                if let Some(reason) = fault {
                    st.insn_fault = Some((pc, reason));
                    drop(st);
                    let _ = uc.emu_stop();
                    return;
                }
                st.stub_hits.push(StubHit {
                    stub_va: pc,
                    name: stub.name,
                    r0_in: r0,
                    r1_in: r1,
                    r0_out,
                });
            }

            // Emulate `BX lr` including ARM/Thumb interworking bit in `lr[0]`.
            let _ = uc.set_pc(u64::from(lr));
            if (lr & !1) == RETURN_TRAMPOLINE_VA {
                let _ = uc.emu_stop();
            }
        }
    })
    .map_err(|e| EmuError::Setup {
        detail: format!("add_code_hook: {e:?}"),
    })?;

    // 2. Write-log hook auditing all non-stack stores.
    uc.add_mem_hook(
        HookType::MEM_WRITE,
        1,
        0,
        |uc, _mtype, addr, size, value| {
            if !uc.get_data().borrow().active {
                return true;
            }
            // Work around Unicorn 2.1.5 `cputlb.c:2205` + `translate.c:775,11373,11825`:
            // before invoking a `UC_HOOK_MEM_WRITE` callback on a predicated Thumb-2
            // store inside an `IT` block, Unicorn calls `cpu_restore_state()` mid-TB,
            // writing `env->condexec_bits = data[1]` without aborting the TB. QEMU's
            // `arm_tr_tb_start` assumes `env->condexec_bits == 0` throughout a TB and
            // `gen_set_condexec` only writes it back when `s->condexec_mask != 0`, so
            // stale `IT` bits would otherwise leak into the next TB. Clearing `IT[7:0]`
            // here restores QEMU's exact mid-TB invariant (a TB ending mid-`IT` still
            // emits `gen_set_condexec`, and any later fault re-runs `cpu_restore_state`).
            if let Ok(cpsr) = uc.reg_read(RegisterARM::CPSR) {
                let cpsr32 = cpsr as u32;
                if (cpsr32 & CPSR_IT_MASK) != 0 {
                    let _ = uc.reg_write(RegisterARM::CPSR, u64::from(cpsr32 & !CPSR_IT_MASK));
                }
            }
            let mut st = uc.get_data().borrow_mut();
            let addr32 = addr as u32;
            let size32 = size as u32;
            let active_stack_lo = STACK_BASE_VA + REDZONE_BYTES;
            let active_stack_hi = CALLER_SP_VA;
            let end = addr32.saturating_add(size32);
            if addr32 >= active_stack_lo && end <= active_stack_hi {
                st.stack_writes += 1;
            } else {
                let pc = st.last_pc;
                st.non_stack_writes.push(MemoryWriteRecord {
                    pc,
                    addr: addr32,
                    size: size32,
                    value: value as u64,
                });
            }
            true
        },
    )
    .map_err(|e| EmuError::Setup {
        detail: format!("add_mem_hook(MEM_WRITE): {e:?}"),
    })?;

    // 3. Fail-closed trap on any unmapped or permission-violating memory access.
    uc.add_mem_hook(
        HookType::MEM_INVALID,
        1,
        0,
        |uc, mtype, addr, size, _value| {
            let kind = match mtype {
                MemType::READ_UNMAPPED => MemoryFaultKind::ReadUnmapped,
                MemType::WRITE_UNMAPPED => MemoryFaultKind::WriteUnmapped,
                MemType::FETCH_UNMAPPED => MemoryFaultKind::FetchUnmapped,
                MemType::READ_PROT => MemoryFaultKind::ReadProtected,
                MemType::WRITE_PROT => MemoryFaultKind::WriteProtected,
                MemType::FETCH_PROT => MemoryFaultKind::FetchProtected,
                _ => MemoryFaultKind::WriteUnmapped,
            };
            let pc_reg = uc.reg_read(RegisterARM::PC).unwrap_or(0) as u32;
            let mut st = uc.get_data().borrow_mut();
            let pc = if matches!(
                kind,
                MemoryFaultKind::FetchUnmapped | MemoryFaultKind::FetchProtected
            ) {
                pc_reg
            } else if st.last_pc != 0 {
                st.last_pc
            } else {
                pc_reg
            };
            if st.mem_fault.is_none() {
                st.mem_fault = Some((pc, addr as u32, size as u32, kind));
            }
            false
        },
    )
    .map_err(|e| EmuError::Setup {
        detail: format!("add_mem_hook(MEM_INVALID): {e:?}"),
    })?;

    // 4. Fail-closed trap on undefined instructions and unexpected exceptions (SVC/UDF/BKPT).
    uc.add_insn_invalid_hook(|uc| {
        let pc = uc.reg_read(RegisterARM::PC).unwrap_or(0) as u32;
        let mut st = uc.get_data().borrow_mut();
        if st.insn_fault.is_none() {
            st.insn_fault = Some((pc, "undefined instruction".into()));
        }
        false
    })
    .map_err(|e| EmuError::Setup {
        detail: format!("add_insn_invalid_hook: {e:?}"),
    })?;

    uc.add_intr_hook(|uc, intno| {
        let pc = uc.reg_read(RegisterARM::PC).unwrap_or(0) as u32;
        let mut st = uc.get_data().borrow_mut();
        let fault_pc = if st.last_pc != 0 { st.last_pc } else { pc };
        if st.insn_fault.is_none() {
            st.insn_fault = Some((fault_pc, format!("cpu exception #{intno}")));
        }
        drop(st);
        let _ = uc.emu_stop();
    })
    .map_err(|e| EmuError::Setup {
        detail: format!("add_intr_hook: {e:?}"),
    })?;

    Ok(())
}
