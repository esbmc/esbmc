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

/* The users and groups that this process acts as, drawn when one of them is
 * first asked for. */
static struct
{
  _Bool known;
  uid_t uid, euid;
  gid_t gid, egid;
} __esbmc_ids;

static void __esbmc_draw_ids(void)
{
__ESBMC_HIDE:;
  if (__esbmc_ids.known)
    return;
  __esbmc_ids.known = 1;
  __esbmc_ids.uid = nondet_uint();
  __esbmc_ids.euid = nondet_uint();
  __esbmc_ids.gid = nondet_uint();
  __esbmc_ids.egid = nondet_uint();
}

#  define __ESBMC_ID_GETTER(type, function, field)                             \
    type function(void)                                                        \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      __ESBMC_atomic_begin();                                                  \
      __esbmc_draw_ids();                                                      \
      type id = __esbmc_ids.field;                                             \
      __ESBMC_atomic_end();                                                    \
      return id;                                                               \
    }

__ESBMC_ID_GETTER(uid_t, getuid, uid)
__ESBMC_ID_GETTER(uid_t, geteuid, euid)
__ESBMC_ID_GETTER(gid_t, getgid, gid)
__ESBMC_ID_GETTER(gid_t, getegid, egid)
#  undef __ESBMC_ID_GETTER

/* Who may change an ID depends on the saved one, which is not modelled, so each
 * call may fail. setuid() sets the real ID only for a privileged process. */
#  define __ESBMC_ID_SETTER(type, function, field, real, sets_real)            \
    int function(type id)                                                      \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      if (nondet_bool())                                                       \
      {                                                                        \
        __ESBMC_fail_errno();                                                  \
        return -1;                                                             \
      }                                                                        \
      __ESBMC_atomic_begin();                                                  \
      __esbmc_draw_ids();                                                      \
      if (sets_real && (__esbmc_ids.euid == 0 || nondet_bool()))               \
        __esbmc_ids.real = id;                                                 \
      __esbmc_ids.field = id;                                                  \
      __ESBMC_atomic_end();                                                    \
      return 0;                                                                \
    }

__ESBMC_ID_SETTER(uid_t, setuid, euid, uid, 1)
__ESBMC_ID_SETTER(uid_t, seteuid, euid, uid, 0)
__ESBMC_ID_SETTER(gid_t, setgid, egid, gid, 1)
__ESBMC_ID_SETTER(gid_t, setegid, egid, gid, 0)
#  undef __ESBMC_ID_SETTER

/* A process group is the process ID of its leader. */
static pid_t __esbmc_any_pid(_Bool may_fail)
{
__ESBMC_HIDE:;
  pid_t pid = nondet_int();
  __ESBMC_assume(pid > 0 || (may_fail && pid == -1));
  if (pid == -1)
    __ESBMC_fail_errno();
  return pid;
}

pid_t getpgrp(void)
{
__ESBMC_HIDE:;
  return __esbmc_any_pid(0);
}

pid_t getpgid(pid_t pid)
{
__ESBMC_HIDE:;
  return __esbmc_any_pid(1);
}

pid_t getsid(pid_t pid)
{
__ESBMC_HIDE:;
  return __esbmc_any_pid(1);
}

/* The new session has the process ID of its leader, the caller. */
pid_t setsid(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return getpid();
  __ESBMC_fail_errno();
  return -1;
}

int setpgid(pid_t pid, pid_t group)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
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
