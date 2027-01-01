#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <unistd.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

// Cuts the path. The run can then find a violation, but not a proof. Not for
// use in an atomic section: the cut would hide other paths' interleavings.
void __ESBMC_unsupported(const char *construct);

/* Whether mmap (mman.c) made a mapping that a child of this process shares. */
_Bool __esbmc_has_shared_mapping = 0;
/* Whether another process may map the same files as this one. */
_Bool __esbmc_has_forked = 0;

/* The identity of this process, drawn when it is first asked for. */
static pid_t __esbmc_pid = 0;

pid_t getpid(void)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  if (!__esbmc_pid)
  {
    __esbmc_pid = nondet_int();
    __ESBMC_assume(__esbmc_pid > 0);
  }
  pid_t pid = __esbmc_pid;
  __ESBMC_atomic_end();
  return pid;
}

/* The parent may end, so that the result changes. */
pid_t getppid(void)
{
__ESBMC_HIDE:;
  pid_t parent = nondet_int();
  __ESBMC_assume(parent >= 0);
  return parent;
}

/* Both processes are explored, as two separate outcomes, so neither sees what
 * the other writes to a shared mapping. */
pid_t fork(void)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool shares_memory = __esbmc_has_shared_mapping;
  __esbmc_has_forked = 1;
  __ESBMC_atomic_end();
  if (shares_memory)
    __ESBMC_unsupported("fork after mmap with MAP_SHARED");
  pid_t self = getpid();
  pid_t child = nondet_int();
  __ESBMC_assume(child >= -1 && child != self);
  if (child == -1)
    __ESBMC_fail_errno();
  else if (child == 0)
  {
    pid_t pid = nondet_int();
    __ESBMC_assume(pid > 0 && pid != self);
    __ESBMC_atomic_begin();
    __esbmc_pid = pid;
    __ESBMC_atomic_end();
  }
  return child;
}

int getgroups(int size, gid_t groups[])
{
__ESBMC_HIDE:;
  if (size < 0)
  {
    errno = EINVAL;
    return -1;
  }
  int count = nondet_int();
  __ESBMC_assume(count >= -1 && (size == 0 || count <= size));
  if (count == -1)
  {
    __ESBMC_fail_errno();
    return -1;
  }
  // With a size of 0, only the number is asked for.
  for (int i = 0; i < size; i++)
    if (i < count)
      groups[i] = nondet_uint();
  return count;
}

/* These return only if they fail. */
int execv(const char *path, char *const argv[])
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

int execve(const char *path, char *const argv[], char *const envp[])
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

int execvp(const char *file, char *const argv[])
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

int execl(const char *path, const char *arg, ...)
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

int execle(const char *path, const char *arg, ...)
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}

int execlp(const char *file, const char *arg, ...)
{
__ESBMC_HIDE:;
  __ESBMC_fail_errno();
  return -1;
}
#endif
