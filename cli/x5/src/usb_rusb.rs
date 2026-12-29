//! Native `rusb` (`libusb`) USB transport adapter for `gr_fw::targets::fujifilm_xhalf::usb::UsbTransport`, device
//! enumeration for `2aad:6500` (`SP5K_USB_MODE_APITEST`) and `2aad:6503` (`SP5K_USB_MODE_PCCAM`),
//! and platform-specific guidance (`SPEC.md` §3.3, §8.2, §8.3).

use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use gr_fw::targets::fujifilm_xhalf::constants::{
    USB_APITEST_CLAIM_INTERFACE, USB_APITEST_CONFIG, USB_PID_APITEST, USB_PID_PCCAM, USB_VID_ICATCH,
};
use gr_fw::targets::fujifilm_xhalf::usb::{
    Ep0InRequest, Ep0OutTransfer, UsbCameraMode, UsbDeviceInfo, UsbTransport,
};
use gr_fw::targets::fujifilm_xhalf::{Result as CoreResult, X5Error};
use rusb::{Context as LibusbContext, Device, DeviceHandle, UsbContext};

/// UVC VideoControl interface index on `2aad:6503` (`SP5K_USB_MODE_PCCAM`).
const UVC_VC_INTERFACE: u8 = 0;

/// Fallback UVC Extension Unit `bUnitID` when not extracted from the active VC extra descriptors.
const DEFAULT_UVC_XU_UNIT_ID: u8 = 3;

/// Discovered X half service-mode USB device (`2aad:6500` or `2aad:6503`).
#[derive(Debug, Clone)]
pub struct DetectedCamera {
    pub bus: u8,
    pub address: u8,
    pub info: UsbDeviceInfo,
    pub interfaces: Vec<(u8, u8)>,
}

impl DetectedCamera {
    pub const fn mode_label(&self) -> &'static str {
        match self.info.mode {
            UsbCameraMode::ApiTest => "SP5K_USB_MODE_APITEST (2aad:6500, Path 1A EP0 0xC2/0xC0)",
            UsbCameraMode::PcCam => "SP5K_USB_MODE_PCCAM (2aad:6503, Path 1B UVC XU CS=0x1C)",
        }
    }
}

fn inspect_device<T: UsbContext>(device: &Device<T>) -> Result<Option<DetectedCamera>> {
    let desc = device
        .device_descriptor()
        .context("failed to read USB device descriptor")?;
    let vid = desc.vendor_id();
    let pid = desc.product_id();
    let Some(mode) = UsbCameraMode::from_vid_pid(vid, pid) else {
        return Ok(None);
    };

    let mut interfaces = Vec::new();
    if let Ok(cfg) = device
        .active_config_descriptor()
        .or_else(|_| device.config_descriptor(0))
    {
        for iface in cfg.interfaces() {
            if let Some(d) = iface.descriptors().next() {
                interfaces.push((d.interface_number(), d.class_code()));
            }
        }
    }

    Ok(Some(DetectedCamera {
        bus: device.bus_number(),
        address: device.address(),
        info: UsbDeviceInfo {
            vendor_id: vid,
            product_id: pid,
            mode,
        },
        interfaces,
    }))
}

/// Discover the UVC Extension Unit `bUnitID` from a `2aad:6503` VideoControl (`CS_INTERFACE = 0x24`,
/// `VC_EXTENSION_UNIT = 0x06`) class-specific descriptor, falling back to [`DEFAULT_UVC_XU_UNIT_ID`].
fn find_uvc_xu_unit_id<T: UsbContext>(device: &Device<T>) -> u8 {
    let Ok(cfg) = device
        .active_config_descriptor()
        .or_else(|_| device.config_descriptor(0))
    else {
        return DEFAULT_UVC_XU_UNIT_ID;
    };
    for iface in cfg.interfaces() {
        for d in iface.descriptors() {
            if d.interface_number() != UVC_VC_INTERFACE {
                continue;
            }
            let mut extra = d.extra();
            while extra.len() >= 4 {
                let len = extra[0] as usize;
                if len < 4 || len > extra.len() {
                    break;
                }
                if extra[1] == 0x24 && extra[2] == 0x06 {
                    return extra[3];
                }
                extra = &extra[len..];
            }
        }
    }
    DEFAULT_UVC_XU_UNIT_ID
}

/// Enumerate all connected X half service-mode USB devices (`2aad:6500` and `2aad:6503`).
pub fn scan_cameras() -> Result<Vec<DetectedCamera>> {
    let ctx = LibusbContext::new().context("failed to initialize libusb context")?;
    let devices = ctx.devices().context("failed to enumerate USB devices")?;
    let mut found = Vec::new();
    for dev in devices.iter() {
        if let Some(cam) = inspect_device(&dev)? {
            found.push(cam);
        }
    }
    Ok(found)
}

/// Live `rusb` transport wrapping an opened `2aad:6500` or `2aad:6503` device handle.
pub struct RusbTransport {
    handle: DeviceHandle<LibusbContext>,
    info: UsbDeviceInfo,
    claimed_interface: Option<u8>,
    uvc_xu_unit_id: u8,
    timeout: Duration,
}

impl RusbTransport {
    fn open(expected_mode: UsbCameraMode, timeout: Duration) -> Result<Self> {
        let (expected_vid, expected_pid) = match expected_mode {
            UsbCameraMode::ApiTest => (USB_VID_ICATCH, USB_PID_APITEST),
            UsbCameraMode::PcCam => (USB_VID_ICATCH, USB_PID_PCCAM),
        };
        let ctx = LibusbContext::new().context("failed to initialize libusb context")?;
        let devices = ctx.devices().context("failed to enumerate USB devices")?;

        let mut other = None;
        for dev in devices.iter() {
            let Some(cam) = inspect_device(&dev)? else {
                continue;
            };
            if cam.info.mode == expected_mode {
                let xu_unit = if expected_mode == UsbCameraMode::PcCam {
                    find_uvc_xu_unit_id(&dev)
                } else {
                    DEFAULT_UVC_XU_UNIT_ID
                };
                let handle = dev.open().map_err(|e| format_open_error(&cam, e))?;
                let _ = handle.set_auto_detach_kernel_driver(true);
                return Ok(Self {
                    handle,
                    info: cam.info,
                    claimed_interface: None,
                    uvc_xu_unit_id: xu_unit,
                    timeout,
                });
            }
            other = Some(cam);
        }

        if let Some(found) = other {
            bail!(
                "expected camera {:04x}:{:04x}, but found {:04x}:{:04x} ({}).",
                expected_vid,
                expected_pid,
                found.info.vendor_id,
                found.info.product_id,
                found.mode_label()
            );
        }

        bail!(
            "no Fujifilm X half detected in {:04x}:{:04x} service mode. \
             Ensure EnableTest.txt ('1\\n', >= 1 byte) is on the SD root, set STILL/MOVIE = MOVIE \
             and FLASH = ON, hold [PLAY] while powering on into Clbt (BootKey 0x00300002), and \
             connect a data-capable USB-C cable (SPEC.md §3.2–§3.3).{}",
            expected_vid,
            expected_pid,
            platform_permission_hint()
        );
    }

    pub fn open_apitest() -> Result<Self> {
        let mut t = Self::open(UsbCameraMode::ApiTest, Duration::from_secs(5))?;
        let _ = t.handle.set_active_configuration(USB_APITEST_CONFIG);
        t.handle
            .claim_interface(USB_APITEST_CLAIM_INTERFACE)
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to claim APITEST interface {USB_APITEST_CLAIM_INTERFACE} on 2aad:6500: {e}{}",
                    platform_permission_hint()
                )
            })?;
        t.claimed_interface = Some(USB_APITEST_CLAIM_INTERFACE);
        Ok(t)
    }

    pub fn open_uvc() -> Result<Self> {
        let mut t = Self::open(UsbCameraMode::PcCam, Duration::from_secs(5))?;
        t.handle
            .claim_interface(UVC_VC_INTERFACE)
            .with_context(|| {
                format!("failed to claim UVC VC interface {UVC_VC_INTERFACE} on 2aad:6503")
            })?;
        t.claimed_interface = Some(UVC_VC_INTERFACE);
        Ok(t)
    }
}

impl Drop for RusbTransport {
    fn drop(&mut self) {
        if let Some(iface) = self.claimed_interface.take() {
            let _ = self.handle.release_interface(iface);
        }
    }
}

impl UsbTransport for RusbTransport {
    fn device_info(&self) -> CoreResult<UsbDeviceInfo> {
        Ok(self.info)
    }

    fn control_out(&mut self, transfer: &Ep0OutTransfer) -> CoreResult<()> {
        let payload = transfer.data();
        let written = self
            .handle
            .write_control(
                transfer.bm_request_type(),
                transfer.b_request(),
                transfer.w_value(),
                transfer.w_index(),
                payload,
                self.timeout,
            )
            .map_err(|e| map_rusb_error("EP0 OUT 0xC2", e))?;
        if written != payload.len() {
            return Err(X5Error::UsbIo(format!(
                "short EP0 OUT 0xC2 write: {written}/{} bytes",
                payload.len()
            )));
        }
        Ok(())
    }

    fn control_in(&mut self, request: &Ep0InRequest) -> CoreResult<Vec<u8>> {
        let mut buf = vec![0u8; request.w_length() as usize];
        let read = self
            .handle
            .read_control(
                request.bm_request_type(),
                request.b_request(),
                request.w_value(),
                request.w_index(),
                &mut buf,
                self.timeout,
            )
            .map_err(|e| map_rusb_error("EP0 IN 0xC0/0x0049", e))?;
        buf.truncate(read);
        Ok(buf)
    }

    fn uvc_xu_set_cur(&mut self, selector: u8, payload: &[u8]) -> CoreResult<()> {
        let w_value = (selector as u16) << 8;
        let w_index = ((self.uvc_xu_unit_id as u16) << 8) | (UVC_VC_INTERFACE as u16);
        let written = self
            .handle
            .write_control(0x21, 0x01, w_value, w_index, payload, self.timeout)
            .map_err(|e| map_rusb_error("UVC XU SET_CUR CS=0x1C", e))?;
        if written != payload.len() {
            return Err(X5Error::UsbIo(format!(
                "short UVC XU SET_CUR write: {written}/{} bytes",
                payload.len()
            )));
        }
        Ok(())
    }

    fn sleep_ms(&mut self, ms: u32) {
        thread::sleep(Duration::from_millis(u64::from(ms)));
    }
}

fn map_rusb_error(op: &str, err: rusb::Error) -> X5Error {
    match err {
        rusb::Error::Access => X5Error::UsbSecurityError(format!("{op}: {err}")),
        rusb::Error::NoDevice => X5Error::UsbNoDevice,
        _ => X5Error::UsbIo(format!("{op}: {err}")),
    }
}

fn format_open_error(cam: &DetectedCamera, err: rusb::Error) -> anyhow::Error {
    anyhow::anyhow!(
        "failed to open {:04x}:{:04x} (bus {}, addr {}): {err}{}",
        cam.info.vendor_id,
        cam.info.product_id,
        cam.bus,
        cam.address,
        platform_permission_hint()
    )
}

/// Platform-specific USB access guidance (`SPEC.md` §8.2.2, §8.3).
pub fn platform_permission_hint() -> &'static str {
    if cfg!(target_os = "windows") {
        "\nWindows note: Windows is not supported in v1 (stock 2aad:6500 omits MS OS 1.0/2.0 WinUSB \
         descriptors; see SPEC.md §8.3 or use macOS / Linux / ChromeOS / Android)."
    } else if cfg!(target_os = "linux") {
        "\nLinux note: install /etc/udev/rules.d/70-x5-xhalf.rules:\n  \
         SUBSYSTEM==\"usb\", ATTR{idVendor}==\"2aad\", ATTR{idProduct}==\"6500\", TAG+=\"uaccess\"\n\
         and run `sudo udevadm control --reload-rules && sudo udevadm trigger` (SPEC.md §8.2.2)."
    } else {
        ""
    }
}
