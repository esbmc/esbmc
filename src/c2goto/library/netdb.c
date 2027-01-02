#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <netdb.h>
#  include <netinet/in.h>
#  include <stddef.h>
#  include <stdlib.h>
#  include <string.h>
#  include <sys/socket.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Which hosts, services and protocols exist is not modelled. As POSIX allows,
 * each call but getaddrinfo() overwrites the entry of the one before it. A list
 * of addresses or aliases has at most two entries or one, respectively. */
static struct hostent __esbmc_host;
static struct servent __esbmc_service;
static struct protoent __esbmc_protocol;

#  if defined(__linux__)
static int __esbmc_h_errno;

int *__h_errno_location(void)
{
__ESBMC_HIDE:;
  return &__esbmc_h_errno;
}
#  elif !defined(h_errno)
int h_errno;
#  endif

/* Any string, as getenv returns. */
static char *__esbmc_any_text(void)
{
__ESBMC_HIDE:;
  size_t size = nondet_ulong();
  __ESBMC_assume(size >= 1);
  char *text = __ESBMC_alloca(size);
  text[size - 1] = 0;
  return text;
}

static char *__esbmc_text_copy(const char *text)
{
__ESBMC_HIDE:;
  char *copy = __ESBMC_alloca(strlen(text) + 1);
  strcpy(copy, text);
  return copy;
}

static char **__esbmc_any_aliases(void)
{
__ESBMC_HIDE:;
  char **aliases = __ESBMC_alloca(2 * sizeof(char *));
  aliases[0] = nondet_bool() ? __esbmc_any_text() : NULL;
  aliases[1] = NULL;
  return aliases;
}

static struct hostent *__esbmc_find_host(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    h_errno = nondet_int();
    __ESBMC_assume(h_errno > 0);
    return NULL;
  }
  struct in_addr *addresses = __ESBMC_alloca(2 * sizeof(struct in_addr));
  char **list = __ESBMC_alloca(3 * sizeof(char *));
  list[0] = (char *)&addresses[0];
  list[1] = nondet_bool() ? (char *)&addresses[1] : NULL;
  list[2] = NULL;
  __esbmc_host.h_name = __esbmc_any_text();
  __esbmc_host.h_aliases = __esbmc_any_aliases();
  __esbmc_host.h_addrtype = AF_INET;
  __esbmc_host.h_length = sizeof(struct in_addr);
  __esbmc_host.h_addr_list = list;
  return &__esbmc_host;
}

struct hostent *gethostbyname(const char *name)
{
__ESBMC_HIDE:;
  __ESBMC_assert(name != NULL, "gethostbyname: name must not be NULL");
  return __esbmc_find_host();
}

struct hostent *gethostbyaddr(const void *address, socklen_t length, int type)
{
__ESBMC_HIDE:;
  __ESBMC_assert(address != NULL, "gethostbyaddr: address must not be NULL");
  return __esbmc_find_host();
}

static struct servent *
__esbmc_find_service(const char *name, int port, const char *protocol)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return NULL;
  __esbmc_service.s_name = name ? __esbmc_text_copy(name) : __esbmc_any_text();
  __esbmc_service.s_aliases = __esbmc_any_aliases();
  __esbmc_service.s_port = port;
  __esbmc_service.s_proto =
    protocol ? __esbmc_text_copy(protocol) : __esbmc_any_text();
  return &__esbmc_service;
}

struct servent *getservbyname(const char *name, const char *protocol)
{
__ESBMC_HIDE:;
  __ESBMC_assert(name != NULL, "getservbyname: name must not be NULL");
  // In network byte order, but still a value of 16 bits.
  return __esbmc_find_service(name, nondet_ushort(), protocol);
}

struct servent *getservbyport(int port, const char *protocol)
{
__ESBMC_HIDE:;
  return __esbmc_find_service(NULL, port, protocol);
}

static struct protoent *__esbmc_find_protocol(const char *name, int number)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return NULL;
  __esbmc_protocol.p_name = name ? __esbmc_text_copy(name) : __esbmc_any_text();
  __esbmc_protocol.p_aliases = __esbmc_any_aliases();
  __esbmc_protocol.p_proto = number;
  return &__esbmc_protocol;
}

struct protoent *getprotobyname(const char *name)
{
__ESBMC_HIDE:;
  __ESBMC_assert(name != NULL, "getprotobyname: name must not be NULL");
  return __esbmc_find_protocol(name, nondet_uchar());
}

struct protoent *getprotobynumber(int number)
{
__ESBMC_HIDE:;
  return __esbmc_find_protocol(NULL, number);
}

/* An entry of the list that getaddrinfo() returns, with its address. */
struct __esbmc_address
{
  struct addrinfo info;
  union
  {
    struct sockaddr any;
    struct sockaddr_in v4;
    struct sockaddr_in6 v6;
  } address;
};

static struct addrinfo *__esbmc_new_address(const struct addrinfo *hints)
{
__ESBMC_HIDE:;
  struct __esbmc_address *entry = malloc(sizeof(struct __esbmc_address));
  if (!entry)
    return NULL;
  int family = hints ? hints->ai_family : AF_UNSPEC;
  if (family == AF_UNSPEC)
    family = nondet_bool() ? AF_INET : AF_INET6;
  int type = hints ? hints->ai_socktype : 0;
  int protocol = hints ? hints->ai_protocol : 0;
  struct addrinfo *info = &entry->info;
  info->ai_flags = nondet_int();
  info->ai_family = family;
  info->ai_socktype = type ? type : nondet_int();
  info->ai_protocol = protocol ? protocol : nondet_int();
  info->ai_addrlen = family == AF_INET ? sizeof(struct sockaddr_in)
                                       : sizeof(struct sockaddr_in6);
  info->ai_addr = &entry->address.any;
  info->ai_addr->sa_family = family;
  info->ai_canonname = NULL;
  info->ai_next = NULL;
  return info;
}

int getaddrinfo(
  const char *__restrict node,
  const char *__restrict service,
  const struct addrinfo *__restrict hints,
  struct addrinfo **__restrict result)
{
__ESBMC_HIDE:;
  if (!node && !service)
    return EAI_NONAME;
  if (
    hints && hints->ai_family != AF_UNSPEC && hints->ai_family != AF_INET &&
    hints->ai_family != AF_INET6)
    return EAI_FAMILY;
  int error = nondet_int();
  if (error == EAI_SYSTEM)
    __ESBMC_fail_errno();
  if (error != 0)
    return error;
  struct addrinfo *first = __esbmc_new_address(hints);
  if (!first)
    return EAI_MEMORY;
  if (nondet_bool())
    first->ai_next = __esbmc_new_address(hints);
  if (hints && hints->ai_flags & AI_CANONNAME)
    first->ai_canonname = __esbmc_any_text();
  *result = first;
  return 0;
}

void freeaddrinfo(struct addrinfo *list)
{
__ESBMC_HIDE:;
  if (!list)
    return;
  struct addrinfo *next = list->ai_next;
  free(list);
  free(next);
}

const char *gai_strerror(int error)
{
__ESBMC_HIDE:;
  return __esbmc_any_text();
}
#endif
