#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <grp.h>
#  include <stdlib.h>
#  include <string.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);
void __VERIFIER_nondet_memory(void *mem, size_t size);

/* Which groups exist, and their members, is not modelled: gr_mem is any
 * pointer, so reading the list is reported. As POSIX allows, each call
 * overwrites the entry that the one before it returned. */
static struct group __esbmc_group;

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

struct group *getgrent(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    // errno tells a failure from the end of the entries.
    if (nondet_bool())
      __ESBMC_fail_errno();
    return NULL;
  }
  struct group any;
  any.gr_name = __esbmc_any_text();
  any.gr_passwd = __esbmc_any_text();
  __esbmc_group = any;
  return &__esbmc_group;
}

struct group *getgrgid(gid_t gid)
{
__ESBMC_HIDE:;
  struct group *group = getgrent();
  if (group)
    group->gr_gid = gid;
  return group;
}

struct group *getgrnam(const char *name)
{
__ESBMC_HIDE:;
  char *copy = __ESBMC_alloca(strlen(name) + 1);
  strcpy(copy, name);
  struct group *group = getgrent();
  if (group)
    group->gr_name = copy;
  return group;
}

static char *__esbmc_text_in(char *buf, size_t size)
{
__ESBMC_HIDE:;
  size_t start = nondet_ulong();
  __ESBMC_assume(start < size);
  return buf + start;
}

/* The strings of GROUP are in BUF. */
static int __esbmc_read_group(
  struct group *group,
  char *buf,
  size_t size,
  struct group **result)
{
__ESBMC_HIDE:;
  *result = NULL;
  if (!size)
    return ERANGE;
  if (nondet_bool())
  {
    // 0 for a group that does not exist.
    int error = nondet_int();
    __ESBMC_assume(error >= 0);
    return error;
  }
  __VERIFIER_nondet_memory(buf, size);
  buf[size - 1] = 0;
  struct group any;
  any.gr_name = __esbmc_text_in(buf, size);
  any.gr_passwd = __esbmc_text_in(buf, size);
  *group = any;
  *result = group;
  return 0;
}

int getgrgid_r(
  gid_t gid,
  struct group *group,
  char *buf,
  size_t size,
  struct group **result)
{
__ESBMC_HIDE:;
  int error = __esbmc_read_group(group, buf, size, result);
  if (*result)
    group->gr_gid = gid;
  return error;
}

int getgrnam_r(
  const char *name,
  struct group *group,
  char *buf,
  size_t size,
  struct group **result)
{
__ESBMC_HIDE:;
  int error = __esbmc_read_group(group, buf, size, result);
  if (*result)
    __ESBMC_assume(strcmp(group->gr_name, name) == 0);
  return error;
}
#endif
