/*
 * Clean-room freestanding LD_PRELOAD socket-tuning shim for Ricoh GR IV v1.21
 * Core 3 Linux webapid (ARMv7-A EABI soft-float, /lib/ld-linux.so.3).
 *
 * Loaded ONLY for webapid (via `/usr/bin/run_app /bin/busybox env LD_PRELOAD=...`,
 * never inherited by run_app itself) when Core 3 G4LX (0x50ac1000 == 0x584c3447)
 * has b31 | b26 armed and passes the complement guard. Stock /usr/bin/webapid
 * remains 100% byte-identical on SquashFS.
 *
 * Intercepts accept(2) and accept4(2), forwarding to libc via
 * dlsym(RTLD_NEXT, ...) so glibc pthread cancellation-point semantics are
 * preserved verbatim (F10). Checks both getsockname() (AF_INET / AF_INET6) and
 * getsockopt(SOL_SOCKET, SO_TYPE) == SOCK_STREAM before applying best-effort
 * TCP_NODELAY + keepalive + TCP_USER_TIMEOUT, preserving errno and leaving
 * AF_UNIX (e.g. gRPC /tmp/webapid_camev.sock) and non-stream sockets untouched.
 *
 * Compiled as a freestanding C TU resolving only libc.so.6 symbols (glibc >=2.34
 * ships dlsym directly inside libc.so.6, already DT_NEEDED by webapid).
 */
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

extern int *__errno_location(void);
extern void *dlsym(void *handle, const char *symbol);
extern int getsockname(int sockfd, void *addr, u32 *addrlen);
extern int getsockopt(int sockfd, int level, int optname, void *optval, u32 *optlen);
extern int setsockopt(int sockfd, int level, int optname, const void *optval, u32 optlen);

#define RTLD_NEXT        ((void *)-1L)
#define ENOSYS           38

#define AF_INET          2
#define AF_INET6         10

#define SOL_SOCKET       1
#define SO_TYPE          3
#define SO_KEEPALIVE     9
#define SOCK_STREAM      1

#define IPPROTO_TCP      6
#define TCP_NODELAY      1
#define TCP_KEEPIDLE     4
#define TCP_KEEPINTVL    5
#define TCP_KEEPCNT      6
#define TCP_USER_TIMEOUT 18

typedef int (*accept_fn_t)(int, void *, u32 *);
typedef int (*accept4_fn_t)(int, void *, u32 *, int);

static accept_fn_t g_real_accept;
static accept4_fn_t g_real_accept4;

static inline void set_int_opt(int fd, int level, int optname, int val) {
    (void)setsockopt(fd, level, optname, &val, (u32)sizeof(val));
}

static void tune_tcp_fd(int fd) {
    int saved_errno = *__errno_location();
    struct {
        u16 family;
        u8 pad[126];
    } ss;
    u32 len = (u32)sizeof(ss);
    ss.family = 0;
    if (getsockname(fd, &ss, &len) != 0) {
        *__errno_location() = saved_errno;
        return;
    }
    if (len < sizeof(u16) || (ss.family != AF_INET && ss.family != AF_INET6)) {
        *__errno_location() = saved_errno;
        return;
    }
    int sock_type = 0;
    u32 tlen = (u32)sizeof(sock_type);
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &sock_type, &tlen) != 0 ||
        tlen != (u32)sizeof(sock_type) || sock_type != SOCK_STREAM) {
        *__errno_location() = saved_errno;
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
    *__errno_location() = saved_errno;
}

__attribute__((visibility("default")))
int accept(int sockfd, void *addr, u32 *addrlen) {
    accept_fn_t fn = __atomic_load_n(&g_real_accept, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (accept_fn_t)dlsym(RTLD_NEXT, "accept");
        if (!fn || fn == accept) {
            *__errno_location() = ENOSYS;
            return -1;
        }
        __atomic_store_n(&g_real_accept, fn, __ATOMIC_RELEASE);
    }
    int rc = fn(sockfd, addr, addrlen);
    if (rc >= 0) {
        tune_tcp_fd(rc);
    }
    return rc;
}

__attribute__((visibility("default")))
int accept4(int sockfd, void *addr, u32 *addrlen, int flags) {
    accept4_fn_t fn = __atomic_load_n(&g_real_accept4, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (accept4_fn_t)dlsym(RTLD_NEXT, "accept4");
        if (!fn || fn == accept4) {
            *__errno_location() = ENOSYS;
            return -1;
        }
        __atomic_store_n(&g_real_accept4, fn, __ATOMIC_RELEASE);
    }
    int rc = fn(sockfd, addr, addrlen, flags);
    if (rc >= 0) {
        tune_tcp_fd(rc);
    }
    return rc;
}
