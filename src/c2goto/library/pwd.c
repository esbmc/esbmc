#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <pwd.h>
#  include <stdlib.h>
#  include <string.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);
void __VERIFIER_nondet_memory(void *mem, size_t size);

/* Which users exist is not modelled. As POSIX allows, each call overwrites the
 * entry that the one before it returned. */
static struct passwd __esbmc_user;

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

struct passwd *getpwent(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    // errno tells a failure from the end of the entries.
    if (nondet_bool())
      __ESBMC_fail_errno();
    return NULL;
  }
  struct passwd any;
  any.pw_name = __esbmc_any_text();
  any.pw_passwd = __esbmc_any_text();
  any.pw_gecos = __esbmc_any_text();
  any.pw_dir = __esbmc_any_text();
  any.pw_shell = __esbmc_any_text();
  __esbmc_user = any;
  return &__esbmc_user;
}

struct passwd *getpwuid(uid_t uid)
{
__ESBMC_HIDE:;
  struct passwd *user = getpwent();
  if (user)
    user->pw_uid = uid;
  return user;
}

struct passwd *getpwnam(const char *name)
{
__ESBMC_HIDE:;
  char *copy = __ESBMC_alloca(strlen(name) + 1);
  strcpy(copy, name);
  struct passwd *user = getpwent();
  if (user)
    user->pw_name = copy;
  return user;
}

static char *__esbmc_text_in(char *buf, size_t size)
{
__ESBMC_HIDE:;
  size_t start = nondet_ulong();
  __ESBMC_assume(start < size);
  return buf + start;
}

/* The strings of USER are in BUF. */
static int __esbmc_read_user(
  struct passwd *user,
  char *buf,
  size_t size,
  struct passwd **result)
{
__ESBMC_HIDE:;
  *result = NULL;
  if (!size)
    return ERANGE;
  if (nondet_bool())
  {
    // 0 for a user that does not exist.
    int error = nondet_int();
    __ESBMC_assume(error >= 0);
    return error;
  }
  __VERIFIER_nondet_memory(buf, size);
  buf[size - 1] = 0;
  struct passwd any;
  any.pw_name = __esbmc_text_in(buf, size);
  any.pw_passwd = __esbmc_text_in(buf, size);
  any.pw_gecos = __esbmc_text_in(buf, size);
  any.pw_dir = __esbmc_text_in(buf, size);
  any.pw_shell = __esbmc_text_in(buf, size);
  *user = any;
  *result = user;
  return 0;
}

int getpwuid_r(
  uid_t uid,
  struct passwd *user,
  char *buf,
  size_t size,
  struct passwd **result)
{
__ESBMC_HIDE:;
  int error = __esbmc_read_user(user, buf, size, result);
  if (*result)
    user->pw_uid = uid;
  return error;
}

int getpwnam_r(
  const char *name,
  struct passwd *user,
  char *buf,
  size_t size,
  struct passwd **result)
{
__ESBMC_HIDE:;
  int error = __esbmc_read_user(user, buf, size, result);
  if (*result)
    __ESBMC_assume(strcmp(user->pw_name, name) == 0);
  return error;
}
#endif
