#include <semaphore.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>

#define __ESBMC_sem_lock_field(a) ((a).__lock)
#define __ESBMC_sem_count_field(a) ((a).__count)
#define __ESBMC_sem_init_field(a) ((a).__init)
#define __ESBMC_sem_waiters(a) ((a).__waiters)

/* Declaration of external variables */
extern unsigned short int __ESBMC_num_threads_running;
extern unsigned short int __ESBMC_blocked_threads_count;
extern void __ESBMC_release_blocked_threads(unsigned int waiters);
extern _Bool __ESBMC_cancel_pending(void);
_Bool nondet_bool(void);

/************************* Sem manipulation routines ************************/

int sem_init(sem_t *__sem, int __pshared, unsigned int __value)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  // ESBMC does not support shared memory at the moment
  // we ignore the __pshared for now
  __ESBMC_assert(__value <= INT_MAX, "Value has exceeded the maximum");
  __ESBMC_sem_lock_field(*__sem) = (__value == 0);
  __ESBMC_sem_count_field(*__sem) = __value;
  __ESBMC_sem_init_field(*__sem) = 1;
  // Re-initialising a contended semaphore frees it: release, don't drop.
  __ESBMC_release_blocked_threads(__ESBMC_sem_waiters(*__sem));
  __ESBMC_sem_waiters(*__sem) = 0;
  __ESBMC_atomic_end();
  return 0;
}

static int sem_init_check(sem_t *__sem)
{
__ESBMC_HIDE:;
  // check whether this sem has been initialized
  __ESBMC_atomic_begin();
  __ESBMC_assert(__ESBMC_sem_init_field(*__sem), "Sem is not initialized");
  __ESBMC_atomic_end();
  return 0;
}

int sem_wait_check(sem_t *__sem)
{
__ESBMC_HIDE:;
  _Bool unlocked = 1;

  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  _Bool cancel = __ESBMC_cancel_pending();
  unlocked = (__ESBMC_sem_lock_field(*__sem) == 0);
  if (unlocked && !cancel)
  {
    __ESBMC_sem_count_field(*__sem) -= 1;
    __ESBMC_assume(!__ESBMC_sem_lock_field(*__sem));
    if (!__ESBMC_sem_count_field(*__sem))
      __ESBMC_sem_lock_field(*__sem) = 1;
  }
  else if (!cancel)
  {
    // Deadlock foo
    __ESBMC_sem_waiters(*__sem)++;
    __ESBMC_blocked_threads_count++;
    // No more threads to run -> croak.
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in sem_wait");
  }
  __ESBMC_atomic_end();

  if (cancel)
    pthread_exit(PTHREAD_CANCELED);
  __ESBMC_assume(unlocked);
  return 0;
}

int sem_wait_nocheck(sem_t *__sem)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  _Bool cancel = __ESBMC_cancel_pending();
  if (!cancel)
  {
    __ESBMC_sem_count_field(*__sem) -= 1;
    __ESBMC_assume(!__ESBMC_sem_lock_field(*__sem));
    if (!__ESBMC_sem_count_field(*__sem))
      __ESBMC_sem_lock_field(*__sem) = 1;
  }
  __ESBMC_atomic_end();
  if (cancel)
    pthread_exit(PTHREAD_CANCELED);
  return 0;
}

// POSIX sem_trywait: take the semaphore if its value is positive, otherwise
// fail with EAGAIN instead of blocking.
int sem_trywait(sem_t *__sem)
{
__ESBMC_HIDE:;
  int ret = 0;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  if (__ESBMC_sem_lock_field(*__sem) == 0)
  {
    __ESBMC_sem_count_field(*__sem) -= 1;
    if (!__ESBMC_sem_count_field(*__sem))
      __ESBMC_sem_lock_field(*__sem) = 1;
  }
  else
  {
    errno = EAGAIN;
    ret = -1;
  }
  __ESBMC_atomic_end();
  return ret;
}

// POSIX sem_timedwait: a semaphore that can be locked at once is taken;
// otherwise it is either posted before the timeout, so the wait succeeds, or
// the call fails with ETIMEDOUT. A timed wait never deadlocks, so the waiting
// arm does not use sem_wait_check.
int sem_timedwait(sem_t *__sem, const struct timespec *__abstime)
{
__ESBMC_HIDE:;
  (void)__abstime;
  _Bool timed_out = 0;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  // sem_wait_nocheck acts on a pending cancellation.
  if (__ESBMC_sem_lock_field(*__sem) != 0 && !__ESBMC_cancel_pending())
    timed_out = nondet_bool();
  __ESBMC_atomic_end();
  if (timed_out)
  {
    errno = ETIMEDOUT;
    return -1;
  }
  return sem_wait_nocheck(__sem);
}

int sem_post(sem_t *__sem)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  __ESBMC_sem_count_field(*__sem) += 1;
  if (__ESBMC_sem_count_field(*__sem))
  {
    __ESBMC_sem_lock_field(*__sem) = 0;
    __ESBMC_release_blocked_threads(__ESBMC_sem_waiters(*__sem));
    __ESBMC_sem_waiters(*__sem) = 0;
  }
  __ESBMC_atomic_end();
  return 0;
}

int sem_getvalue(sem_t *__restrict __sem, int *__restrict __sval)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  // POSIX allows 0 or a negative count while threads wait; report 0.
  int count = __ESBMC_sem_count_field(*__sem);
  *__sval = count < 0 ? 0 : count;
  __ESBMC_atomic_end();
  return 0;
}

int sem_destroy(sem_t *__sem)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_sem_lock_field(*__sem) = -1;
  __ESBMC_release_blocked_threads(__ESBMC_sem_waiters(*__sem));
  __ESBMC_sem_waiters(*__sem) = 0;
  __ESBMC_atomic_end();
  return 0;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <fcntl.h>
#  include <stdarg.h>
#  include <string.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* A named semaphore that this program has opened. No other process is taken to
 * use one that the program creates. */
struct __esbmc_named_sem
{
  sem_t sem;
  const char *name;
  struct __esbmc_named_sem *next;
};
static struct __esbmc_named_sem *__esbmc_named_sems = 0;

/* The entry of NAME. sem_unlink() clears the name of one. */
static struct __esbmc_named_sem *__esbmc_find_sem(const char *name)
{
__ESBMC_HIDE:;
  struct __esbmc_named_sem *entry = __esbmc_named_sems;
  while (entry && (!entry->name || strcmp(entry->name, name) != 0))
    entry = entry->next;
  return entry;
}

sem_t *sem_open(const char *__name, int __oflag, ...)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return SEM_FAILED;
  }
  // Another process may have created one that is opened without O_CREAT.
  unsigned value = nondet_uint();
  __ESBMC_assume(value <= SEM_VALUE_MAX);
  if (__oflag & O_CREAT)
  {
    va_list args;
    va_start(args, __oflag);
    (void)va_arg(args, int);
    value = va_arg(args, unsigned);
    va_end(args);
    if (value > SEM_VALUE_MAX)
    {
      errno = EINVAL;
      return SEM_FAILED;
    }
  }
  struct __esbmc_named_sem *created =
    __ESBMC_alloca(sizeof(struct __esbmc_named_sem));
  char *copy = __ESBMC_alloca(strlen(__name) + 1);
  strcpy(copy, __name);

  __ESBMC_atomic_begin();
  struct __esbmc_named_sem *entry = __esbmc_find_sem(__name);
  _Bool exists = entry != 0;
  if (!exists)
  {
    entry = created;
    sem_init(&entry->sem, 1, value);
    entry->name = copy;
    entry->next = __esbmc_named_sems;
    __esbmc_named_sems = entry;
  }
  __ESBMC_atomic_end();
  if (exists && (__oflag & O_CREAT) && (__oflag & O_EXCL))
  {
    errno = EEXIST;
    return SEM_FAILED;
  }
  return &entry->sem;
}

/* The semaphore keeps its value for the next sem_open(). */
int sem_close(sem_t *__sem)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  sem_init_check(__sem);
  __ESBMC_atomic_end();
  return 0;
}

/* Who has the semaphore open can go on using it. */
int sem_unlink(const char *__name)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  struct __esbmc_named_sem *entry = __esbmc_find_sem(__name);
  if (entry)
    entry->name = 0;
  __ESBMC_atomic_end();
  if (entry)
    return 0;
  __ESBMC_fail_errno();
  return -1;
}
#endif
