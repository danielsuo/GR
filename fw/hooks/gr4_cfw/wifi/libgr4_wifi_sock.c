/*
 * Clean-room freestanding LD_PRELOAD socket-tuning shim for Ricoh GR IV v1.21
 * Core 3 Linux webapid (ARMv7-A EABI soft-float, /lib/ld-linux.so.3).
 *
 * Loaded ONLY when Core 3 G4LX (0x50ac1000 == 0x584c3447) has b31 | b26 armed
 * (via `LD_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so`). Stock
 * /usr/bin/webapid remains 100% byte-identical on SquashFS.
 *
 * Intercepts accept(2) (and accept4(2) for completeness; webapid imports
 * accept@GLIBC_2.4 at GOT 0xda814 / PLT 0x2ea94). Uses raw ARM EABI syscalls
 * (zero libdl/dlsym, zero libc constructor, zero heap, zero static globals)
 * and sets __errno_location() on syscall error. Leaves non-IP sockets (such
 * as gRPC AF_UNIX unix:/tmp/webapid_camev.sock) completely untouched.
 *
 * Compiled as a freestanding C TU resolving only libc.so.6's
 * __errno_location@GLIBC_2.4 (already DT_NEEDED by webapid and run_app).
 */
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

extern int *__errno_location(void);

#define SYS_accept      285
#define SYS_getsockname 286
#define SYS_setsockopt  294
#define SYS_accept4     366

#define AF_INET         2
#define AF_INET6        10

#define SOL_SOCKET      1
#define SO_KEEPALIVE    9

#define IPPROTO_TCP     6
#define TCP_NODELAY     1
#define TCP_KEEPIDLE    4
#define TCP_KEEPINTVL   5
#define TCP_KEEPCNT     6
#define TCP_USER_TIMEOUT 18

static inline int sc3(int nr, long a0, long a1, long a2) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2)
                     : "memory");
    return (int)r0;
}

static inline int sc4(int nr, long a0, long a1, long a2, long a3) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2), "r"(r3)
                     : "memory");
    return (int)r0;
}

static inline int sc5(int nr, long a0, long a1, long a2, long a3, long a4) {
    register long r7 __asm__("r7") = nr;
    register long r0 __asm__("r0") = a0;
    register long r1 __asm__("r1") = a1;
    register long r2 __asm__("r2") = a2;
    register long r3 __asm__("r3") = a3;
    register long r4 __asm__("r4") = a4;
    __asm__ volatile("svc #0"
                     : "+r"(r0)
                     : "r"(r7), "r"(r1), "r"(r2), "r"(r3), "r"(r4)
                     : "memory");
    return (int)r0;
}

static inline void set_int_opt(int fd, int level, int optname, int val) {
    (void)sc5(SYS_setsockopt, fd, level, optname, (long)&val, (long)sizeof(val));
}

static void tune_tcp_fd(int fd) {
    struct {
        u16 family;
        u8 pad[126];
    } ss;
    u32 len = (u32)sizeof(ss);
    ss.family = 0;
    if (sc3(SYS_getsockname, fd, (long)&ss, (long)&len) != 0) {
        return;
    }
    if (len < sizeof(u16) || (ss.family != AF_INET && ss.family != AF_INET6)) {
        return;
    }
    /* Best-effort; never fail an accepted connection or clobber errno.
     * In Linux 5.15 tcp_keepalive_timer(), elapsed is measured from the last
     * received packet/ACK and non-zero TCP_USER_TIMEOUT bypasses TCP_KEEPCNT:
     * probes fire at t=10, 13, 16, 19, 22 s (5 probes) and RST fires at t=25 s
     * (15 s after probe #1). TCP_KEEPCNT=5 matches (10 + 5*3 = 25 s) as fallback.
     * webapid's SendBuffer retains its own 15,000 ms TX timeout.
     */
    set_int_opt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
    set_int_opt(fd, SOL_SOCKET, SO_KEEPALIVE, 1);
    set_int_opt(fd, IPPROTO_TCP, TCP_KEEPIDLE, 10);
    set_int_opt(fd, IPPROTO_TCP, TCP_KEEPINTVL, 3);
    set_int_opt(fd, IPPROTO_TCP, TCP_KEEPCNT, 5);
    set_int_opt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, 25000);
}

__attribute__((visibility("default")))
int accept(int sockfd, void *addr, u32 *addrlen) {
    int rc = sc3(SYS_accept, sockfd, (long)addr, (long)addrlen);
    if ((u32)rc >= (u32)-4095) {
        *__errno_location() = -rc;
        return -1;
    }
    tune_tcp_fd(rc);
    return rc;
}

__attribute__((visibility("default")))
int accept4(int sockfd, void *addr, u32 *addrlen, int flags) {
    int rc = sc4(SYS_accept4, sockfd, (long)addr, (long)addrlen, flags);
    if ((u32)rc >= (u32)-4095) {
        *__errno_location() = -rc;
        return -1;
    }
    tune_tcp_fd(rc);
    return rc;
}
