#pragma once

#include <stdint.h>
#include <sys/socket.h>

__ESBMC_C_CPP_BEGIN

typedef uint32_t in_addr_t;
typedef uint16_t in_port_t;

struct in_addr {
    in_addr_t s_addr;
};

/* IPv4 socket address */
struct sockaddr_in {
#ifdef __APPLE__
    unsigned char  sin_len; // cppcheck-suppress unusedStructMember
#endif
    sa_family_t    sin_family;
    in_port_t      sin_port; // cppcheck-suppress unusedStructMember
    struct in_addr sin_addr; // cppcheck-suppress unusedStructMember
    unsigned char  sin_zero[8]; // cppcheck-suppress unusedStructMember
};

/* IPv6 address */
struct in6_addr {
    union {
        uint8_t  s6_addr[16]; // cppcheck-suppress unusedStructMember
        uint16_t s6_addr16[8]; // cppcheck-suppress unusedStructMember
        uint32_t s6_addr32[4]; // cppcheck-suppress unusedStructMember
    };
};

/* IPv6 socket address */
struct sockaddr_in6 {
#ifdef __APPLE__
    unsigned char  sin6_len; // cppcheck-suppress unusedStructMember
#endif
    sa_family_t     sin6_family;
    in_port_t       sin6_port; // cppcheck-suppress unusedStructMember
    uint32_t        sin6_flowinfo; // cppcheck-suppress unusedStructMember
    struct in6_addr sin6_addr; // cppcheck-suppress unusedStructMember
    uint32_t        sin6_scope_id; // cppcheck-suppress unusedStructMember
};

#define INADDR_ANY       ((in_addr_t) 0x00000000)
#define INADDR_BROADCAST ((in_addr_t) 0xffffffff)
#define INADDR_LOOPBACK  ((in_addr_t) 0x7f000001)
#define INADDR_NONE      ((in_addr_t) 0xffffffff)

/* Sizes of an address as text */
#define INET_ADDRSTRLEN  16
#define INET6_ADDRSTRLEN 46

/* Is A, in host byte order, a multicast address? */
#define IN_MULTICAST(a) ((((in_addr_t) (a)) & 0xf0000000) == 0xe0000000)

#define IPPROTO_IP    0
#define IPPROTO_ICMP  1
#define IPPROTO_TCP   6
#define IPPROTO_UDP  17
#define IPPROTO_IPV6 41

/* Options of IPPROTO_IP and IPPROTO_IPV6 */
#define IP_TTL             2
#define IP_MULTICAST_IF   32
#define IP_MULTICAST_TTL  33
#define IP_MULTICAST_LOOP 34
#define IP_ADD_MEMBERSHIP  35
#define IP_DROP_MEMBERSHIP 36
#define IPV6_V6ONLY       26

struct ip_mreq {
    struct in_addr imr_multiaddr; // cppcheck-suppress unusedStructMember
    struct in_addr imr_interface; // cppcheck-suppress unusedStructMember
};

/* <sys/types.h> defines these as macros on macOS. */
#undef htonl
#undef htons
#undef ntohl
#undef ntohs

/* As in glibc, here as well as in <arpa/inet.h>. */
uint32_t htonl(uint32_t hostlong);
uint16_t htons(uint16_t hostshort);
uint32_t ntohl(uint32_t netlong);
uint16_t ntohs(uint16_t netshort);

__ESBMC_C_CPP_END
