// Mechanical, mutex-serialized WebUSB transport shell (SPEC.md §3.3.1, §8.2.1, §8.5).
//
// Zero USB vendor/product IDs, EP0 `0xC2`/`0xC0` setup fields, 64-byte header frames, or `g_dbg`
// offset checks exist in this module: every descriptor and packet comes from `wasm/fujifilm-x-half`
// (`x5-core`), and every 1,024-byte status reply is parsed by `fujifilm-x-half-wasm::parse_g_dbg`.

const USB_TRANSFER_TIMEOUT_MS = 5000;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function withTransferTimeout(promise, label) {
  let timer = null;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      reject(
        new TypedUsbError(
          "E_USB_TIMEOUT",
          `Camera USB ${label} timed out after 5 seconds. Check the USB-C cable, reconnect, and try again.`,
        ),
      );
    }, USB_TRANSFER_TIMEOUT_MS);
  });
  return Promise.race([promise, timeout]).finally(() => {
    if (timer !== null) clearTimeout(timer);
  });
}

export class TypedUsbError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "TypedUsbError";
    this.code = code;
  }
}

function classifyBrowserUsbError(err) {
  if (err instanceof TypedUsbError) return err;
  if (err && typeof err.code === "string" && /^E_[A-Z0-9_]+$/.test(err.code)) {
    return new TypedUsbError(err.code, err.message || "Camera USB command failed.");
  }
  const name = err && typeof err.name === "string" ? err.name : "";
  if (name === "NotFoundError") {
    return new TypedUsbError(
      "E_USB_NO_DEVICE",
      "No camera was selected. Make sure your Fujifilm X half is turned on in service mode and connected with a USB-C data cable, then try again.",
    );
  }
  if (name === "SecurityError" || name === "NotAllowedError") {
    return new TypedUsbError(
      "E_USB_SECURITY_ERROR",
      "Your browser was blocked from opening the camera over USB.",
    );
  }
  if (name === "NetworkError" || name === "AbortError" || name === "InvalidStateError") {
    return new TypedUsbError(
      "E_USB_IO",
      "The USB connection to the camera was interrupted. Check the USB-C cable and reconnect.",
    );
  }
  return new TypedUsbError(
    "E_USB_IO",
    "Could not communicate with the camera over USB. Unplug the cable, reconnect, and try again.",
  );
}

export class CameraUsbController {
  #usbSpec;
  #parseGDbg;
  #onStateChange;
  #device = null;
  #claimedInterface = null;
  #mutex = Promise.resolve();
  #disconnectHandler;

  /**
   * @param {object} opts
   * @param {object} opts.usbSpec - `constants.usb` returned by `fujifilm-x-half-wasm::protocol_constants_json`
   * @param {(bytes: Uint8Array) => Promise<object>} opts.parseGDbg - `fujifilm-x-half-wasm::parse_g_dbg` via worker
   * @param {(connected: boolean, info: object|null) => void} opts.onStateChange
   */
  constructor({ usbSpec, parseGDbg, onStateChange }) {
    this.#usbSpec = usbSpec;
    this.#parseGDbg = parseGDbg;
    this.#onStateChange = onStateChange || (() => {});
    this.#disconnectHandler = (event) => {
      if (this.#device && event.device === this.#device) {
        this.#device = null;
        this.#claimedInterface = null;
        this.#onStateChange(false, null);
      }
    };
    if (typeof navigator !== "undefined" && navigator.usb) {
      navigator.usb.addEventListener("disconnect", this.#disconnectHandler);
    }
  }

  static isSupported() {
    return (
      typeof window !== "undefined" &&
      window.isSecureContext === true &&
      typeof navigator !== "undefined" &&
      typeof navigator.usb !== "undefined" &&
      typeof navigator.usb.requestDevice === "function"
    );
  }

  isConnected() {
    return Boolean(this.#device && this.#device.opened);
  }

  /** Serialize every USB lifecycle & EP0 round-trip so concurrent transfers are unrepresentable. */
  #enqueue(fn) {
    const run = this.#mutex.then(fn, fn);
    this.#mutex = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  /** Must be called directly from a user click handler (browser gesture requirement). */
  async connect() {
    if (!CameraUsbController.isSupported()) {
      throw new TypedUsbError(
        "E_USB_NO_DEVICE",
        "Direct USB camera connection requires Google Chrome or Microsoft Edge over HTTPS.",
      );
    }

    // Invoke `requestDevice` synchronously before queuing so transient user activation is preserved.
    let picked;
    try {
      picked = await navigator.usb.requestDevice({
        filters: [
          {
            vendorId: this.#usbSpec.vendor_id,
            productId: this.#usbSpec.product_id,
          },
        ],
      });
    } catch (err) {
      throw classifyBrowserUsbError(err);
    }

    return this.#enqueue(async () => {
      await this.#closeUnlocked();
      if (
        picked.vendorId !== this.#usbSpec.vendor_id ||
        picked.productId !== this.#usbSpec.product_id
      ) {
        throw new TypedUsbError(
          "E_USB_WRONG_DEVICE",
          "The selected USB device is not a Fujifilm X half in service mode.",
        );
      }

      try {
        await picked.open();
        if (
          !picked.configuration ||
          picked.configuration.configurationValue !== this.#usbSpec.configuration
        ) {
          await picked.selectConfiguration(this.#usbSpec.configuration);
        }

        const iface = picked.configuration?.interfaces?.find(
          (candidate) =>
            candidate.interfaceNumber === this.#usbSpec.claim_interface &&
            candidate.alternates?.some(
              (alt) => alt.interfaceClass === this.#usbSpec.vendor_interface_class,
            ),
        );
        if (!iface) {
          throw new TypedUsbError(
            "E_USB_WRONG_DEVICE",
            "The connected USB device did not present the expected Fujifilm X half service interface.",
          );
        }
        await picked.claimInterface(iface.interfaceNumber);
        this.#device = picked;
        this.#claimedInterface = iface.interfaceNumber;
        const summary = {
          productName: picked.productName || "Fujifilm X half",
        };
        this.#onStateChange(true, summary);
        return summary;
      } catch (err) {
        try {
          if (picked.opened) await picked.close();
        } catch {
          // Best-effort cleanup.
        }
        throw classifyBrowserUsbError(err);
      }
    });
  }

  async disconnect() {
    return this.#enqueue(async () => {
      await this.#closeUnlocked();
    });
  }

  async #closeUnlocked() {
    const dev = this.#device;
    const iface = this.#claimedInterface;
    this.#device = null;
    this.#claimedInterface = null;
    if (!dev) return;
    try {
      if (dev.opened && iface !== null) {
        await dev.releaseInterface(iface);
      }
    } catch {
      // Device may already be unplugged.
    }
    try {
      if (dev.opened) {
        await dev.close();
      }
    } catch {
      // Ignore close error on detached handle.
    }
    this.#onStateChange(false, null);
  }

  /**
   * Execute an ordered USB plan emitted by `fujifilm-x-half-wasm` (`plan_tier0_usb`, `plan_tier1_dump_usb`,
   * `evaluate_and_plan_path_2b`, or `plan_hdr3_restore_usb`), waiting for race-free `g_dbg`
   * completion on every single command before advancing.
   */
  async executePlan(plan, onProgress) {
    if (!plan || !plan.poll_request || !Array.isArray(plan.steps)) {
      throw new TypedUsbError("E_USB_CMD_INVALID", "Invalid camera command plan.");
    }
    return this.#enqueue(async () => {
      const dev = this.#device;
      if (!dev || !dev.opened) {
        throw new TypedUsbError(
          "E_USB_NO_DEVICE",
          "Connect your Fujifilm X half over USB-C before running this step.",
        );
      }

      const pollReq = plan.poll_request;
      const total = plan.steps.length;
      let commandsAcked = 0;

      for (let i = 0; i < total; i += 1) {
        const step = plan.steps[i];
        if (onProgress) {
          onProgress({
            index: i,
            total,
            fraction: total > 0 ? i / total : 0,
            stage: step.stage || "Communicating with camera…",
          });
        }

        if (step.kind === "sleep") {
          await sleep(step.duration_ms);
          continue;
        }

        if (step.kind !== "ep0_command") {
          throw new TypedUsbError("E_USB_CMD_INVALID", "Unsupported step in camera command plan.");
        }

        const payload = new Uint8Array(step.packet);
        let outRes;
        try {
          outRes = await withTransferTimeout(
            dev.controlTransferOut(
              {
                requestType: step.setup.request_type,
                recipient: step.setup.recipient,
                request: step.setup.request,
                value: step.setup.value,
                index: step.setup.index,
              },
              payload,
            ),
            "command transfer",
          );
        } catch (err) {
          throw classifyBrowserUsbError(err);
        }

        if (!outRes || outRes.status !== "ok" || outRes.bytesWritten !== payload.byteLength) {
          throw new TypedUsbError(
            "E_USB_IO",
            "Camera rejected a USB transfer (stall or short write). Reconnect and try again.",
          );
        }

        let completed = false;
        for (let poll = 0; poll < step.max_polls; poll += 1) {
          let inRes;
          try {
            inRes = await withTransferTimeout(
              dev.controlTransferIn(
                {
                  requestType: pollReq.request_type,
                  recipient: pollReq.recipient,
                  request: pollReq.request,
                  value: pollReq.value,
                  index: pollReq.index,
                },
                pollReq.length,
              ),
              "status read",
            );
          } catch (err) {
            throw classifyBrowserUsbError(err);
          }

          if (!inRes || inRes.status !== "ok" || !inRes.data) {
            throw new TypedUsbError(
              "E_USB_IO",
              "Camera did not return a status response over USB. Check the cable and try again.",
            );
          }
          const reply = new Uint8Array(
            inRes.data.buffer,
            inRes.data.byteOffset,
            inRes.data.byteLength,
          );
          let parsed;
          try {
            parsed = await this.#parseGDbg(reply);
          } catch (err) {
            throw classifyBrowserUsbError(err);
          }

          if (parsed.state === "complete") {
            completed = true;
            commandsAcked += 1;
            break;
          }
          await sleep(step.poll_interval_ms);
        }

        if (!completed) {
          throw new TypedUsbError(
            "E_USB_TIMEOUT",
            "Camera took too long to finish a step. Wait a few seconds, then check the SD card and reconnect.",
          );
        }
      }

      if (onProgress) {
        onProgress({
          index: total,
          total,
          fraction: 1,
          stage: "Camera step finished.",
        });
      }
      return { commandsAcked };
    });
  }
}
