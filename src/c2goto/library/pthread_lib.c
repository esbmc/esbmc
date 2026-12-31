#include <errno.h>
#include <pthread.h>
#include <stddef.h>

#define CLEANUP_STACK_CHUNK_SIZE 1024

typedef void *(*__ESBMC_thread_start_func_type)(void *);
void __ESBMC_terminate_thread(void);
unsigned int __ESBMC_spawn_thread(void (*)(void));
void __ESBMC_init_thread_local(void);

struct __pthread_start_data
{
  __ESBMC_thread_start_func_type func;
  void *start_arg;
};

struct __pthread_start_data __ESBMC_get_thread_internal_data(pthread_t tid);
void __ESBMC_set_thread_internal_data(
  pthread_t tid,
  struct __pthread_start_data data);

#define __ESBMC_mutex_lock_field(a) ((a).__lock)
#define __ESBMC_mutex_waiters(a) ((a).__count)
#define __ESBMC_mutex_owner_field(a) ((a).__owner)
#define __ESBMC_mutex_kind_field(a) ((a).__kind)
#define __ESBMC_mutex_depth_field(a) ((a).__depth)
/* The attributes of a mutex attribute object, each in its own bits. */
#define __ESBMC_MUTEXATTR_KIND 0x3
#define __ESBMC_MUTEXATTR_PSHARED 0x4
#define __ESBMC_MUTEXATTR_ROBUST 0x8
#define __ESBMC_MUTEXATTR_PROTOCOL 0x30
#define __ESBMC_MUTEXATTR_CEILING 0x7f00
#define __ESBMC_mutexattr_get(a, bits)                                         \
  (((a).__align & (bits)) / ((bits) & -(bits)))
#define __ESBMC_mutexattr_set(a, bits, value)                                  \
  ((a).__align = ((a).__align & ~(bits)) | (value) * ((bits) & -(bits)))
#define __ESBMC_cond_lock_field(a) ((a).__lock)
#define __ESBMC_cond_futex_field(a) ((a).__futex)
#define __ESBMC_cond_nwaiters_field(a) ((a).__nwaiters)
#define __ESBMC_rwlock_readers(a) ((a)->__readers)
#define __ESBMC_rwlock_writer(a) ((a)->__writer)
#define __ESBMC_rwlock_waiters(a) ((a)->__waiters)
#define __ESBMC_barrier_count(a) ((a)->__count)
#define __ESBMC_barrier_arrived(a) ((a)->__arrived)
#define __ESBMC_barrier_generation(a) ((a)->__generation)
#define __ESBMC_barrier_waiters(a) ((a)->__waiters)
#define __ESBMC_spin_lock_field(a) ((a)->__lock)
#define __ESBMC_spin_waiters(a) ((a)->__waiters)

/* Global tracking data. Should all initialize to 0 / false */
__attribute__((
  annotate("__ESBMC_inf_size"))) _Bool __ESBMC_pthread_thread_running[1];

__attribute__((
  annotate("__ESBMC_inf_size"))) _Bool __ESBMC_pthread_thread_ended[1];

__attribute__((
  annotate("__ESBMC_inf_size"))) _Bool __ESBMC_pthread_thread_detach[1];

/* Threads currently blocked in pthread_join waiting for thread[i] to end. */
__attribute__((
  annotate("__ESBMC_inf_size"))) unsigned int __ESBMC_pthread_join_waiters[1];

__attribute__((
  annotate("__ESBMC_inf_size"))) void *__ESBMC_pthread_end_values[1];

void(
  __attribute__((annotate("__ESBMC_inf_size"))) *
  __ESBMC_thread_key_destructors[1])(void *);

static pthread_key_t __ESBMC_next_thread_key = 0;

unsigned short int __ESBMC_num_total_threads = 0;
unsigned short int __ESBMC_num_threads_running = 0;
unsigned short int __ESBMC_blocked_threads_count = 0;

/* Cancels the blocked-count contributions of every thread waiting on one
 * object. Waiter counts live in user-owned storage, so an uninitialised lock
 * can feed an arbitrary value in here; clamping to 0 disables deadlock
 * detection at this instant rather than for the rest of the run. */
void __ESBMC_release_blocked_threads(unsigned int waiters)
{
__ESBMC_HIDE:;
  __ESBMC_blocked_threads_count =
    (waiters >= (unsigned int)__ESBMC_blocked_threads_count)
      ? 0
      : (unsigned short int)(__ESBMC_blocked_threads_count - waiters);
}

/* Per-thread cancellation state. All default to 0:
 *   cancel_requested = false
 *   cancelstate      = PTHREAD_CANCEL_ENABLE  (0)
 *   canceltype       = PTHREAD_CANCEL_DEFERRED (0) */
__attribute__((
  annotate("__ESBMC_inf_size"))) _Bool __ESBMC_pthread_cancel_requested[1];

__attribute__((
  annotate("__ESBMC_inf_size"))) int __ESBMC_pthread_cancelstate[1];

__attribute__((annotate("__ESBMC_inf_size"))) int __ESBMC_pthread_canceltype[1];

/* Whether any thread has been cancelled. Symex folds this scalar but not a read
 * of the arrays above, so without it every cancellation point would explore
 * pthread_exit. Not static: the scheduler ignores this file's statics, and a
 * cancellation point depends on pthread_cancel. */
_Bool __ESBMC_pthread_cancel_used = 0;

pthread_t __ESBMC_get_thread_id(void);

void __ESBMC_really_atomic_begin(void);
void __ESBMC_really_atomic_end(void);

static _Bool pthread_cleanup_enabled = 0;

typedef struct
{
  void *arg;
  void *function;
} cleanup_entry_t;

cleanup_entry_t __esbmc_cleanup_stack[1]
  __attribute__((annotate("__ESBMC_inf_size")));
/* Thread-local rather than an infinite array indexed by thread id, so that
 * symex folds it and the handler loop in pthread_exit unrolls exactly. */
static _Thread_local size_t __esbmc_cleanup_level;

size_t __esbmc_get_cleanup_level(void)
{
  return __esbmc_cleanup_level;
}

void __esbmc_set_cleanup_level(int level)
{
  __esbmc_cleanup_level = level;
}

/* The pthread_once control whose init_routine this thread is running, or NULL.
 * Not a cleanup handler: whether pthread_once runs the routine may be symbolic,
 * and so would be the cleanup level that bounds the loop in pthread_exit. */
static _Thread_local pthread_once_t *__ESBMC_once_running;

/************************** Infinite Array Implementation
 * **************************/

/* Thread-specific data: one value per (thread, key), NULL until set, as a
 * newly created key holds NULL in every thread (#9433). Keys are never
 * reused, so at most __ESBMC_TSD_KEYS_MAX (glibc's PTHREAD_KEYS_MAX) exist. */
#define __ESBMC_TSD_KEYS_MAX 1024

__attribute__((
  annotate("__ESBMC_inf_size"))) static void *__ESBMC_pthread_tsd[1];

static unsigned long tsd_index(pthread_key_t key)
{
__ESBMC_HIDE:;
  return (unsigned long)__ESBMC_get_thread_id() * __ESBMC_TSD_KEYS_MAX + key;
}

/************************** Thread creation and exit **************************/

void __ESBMC_pthread_start_main_hook(void)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_num_total_threads++;
  __ESBMC_num_threads_running++;
  __ESBMC_atomic_end();
}

void __ESBMC_pthread_end_main_hook(void)
{
__ESBMC_HIDE:;
  // We want to be able to access this internal accounting data atomically,
  // but that'll never be permitted by POR, which will see the access and try
  // to generate context switches as a result. So, end the main thread in an
  // atomic state, which will prevent everything but the final from-main switch.
  __ESBMC_atomic_begin();
  __ESBMC_num_threads_running--;
}

/* Called inside the thread-exit atomic section, which is released only
 * around a destructor call: destructors are application code, so other
 * threads interleave with them (#9434). */
static _Bool tsd_destructor_pass(void)
{
__ESBMC_HIDE:;
  _Bool called = 0;
  for (unsigned long i = 0; i < __ESBMC_next_thread_key; ++i)
  {
    void (*destructor)(void *) = __ESBMC_thread_key_destructors[i];
    void *value = __ESBMC_pthread_tsd[tsd_index(i)];
    if (destructor && value)
    {
      __ESBMC_pthread_tsd[tsd_index(i)] = NULL;
      __ESBMC_atomic_end();
      destructor(value);
      __ESBMC_atomic_begin();
      called = 1;
    }
  }
  return called;
}

void pthread_exec_key_destructors(void)
{
__ESBMC_HIDE:;
  // POSIX.1-2017 pthread_key_create: clear each non-NULL value, then call its
  // destructor; repeat while destructors ran, for at most
  // PTHREAD_DESTRUCTOR_ITERATIONS (4) passes. Unrolled rather than looped so
  // that an unwind bound never truncates thread exit.
  if (tsd_destructor_pass() && tsd_destructor_pass() && tsd_destructor_pass())
    tsd_destructor_pass();
}

void pthread_trampoline(void)
{
__ESBMC_HIDE:;
  // Seed each TLS (`__thread`) global to its static initializer in this
  // thread's renaming scope; without this, the per-thread SSA chain
  // (renaming.cpp) starts unconstrained and the first read in the
  // worker function would resolve to nondet (#4434, #4433).
  __ESBMC_init_thread_local();

  pthread_t threadid = __ESBMC_get_thread_id();
  struct __pthread_start_data startdata =
    __ESBMC_get_thread_internal_data(threadid);

  void *exit_val = startdata.func(startdata.start_arg);

  __ESBMC_atomic_begin();
  pthread_exec_key_destructors();
  threadid = __ESBMC_get_thread_id();
  __ESBMC_pthread_end_values[threadid] = exit_val;
  __ESBMC_pthread_thread_ended[threadid] = 1;
  __ESBMC_num_threads_running--;
  __ESBMC_release_blocked_threads(__ESBMC_pthread_join_waiters[threadid]);
  __ESBMC_pthread_join_waiters[threadid] = 0;
  // A thread terminating during a search for a deadlock means there's no
  // deadlock or it can be found down a different path. Proof left as exercise
  // to the reader.
  __ESBMC_assume(__ESBMC_blocked_threads_count == 0);
  __ESBMC_terminate_thread();
  __ESBMC_atomic_end(); // Never reached; doesn't matter.

  // Ensure that we cut all subsequent execution paths.
  __ESBMC_assume(0);
  return;
}

int pthread_create(
  pthread_t *thread,
  const pthread_attr_t *attr,
  void *(*start_routine)(void *),
  void *arg)
{
__ESBMC_HIDE:;
  struct __pthread_start_data startdata = {start_routine, arg};

  __ESBMC_atomic_begin();
  pthread_t threadid = __ESBMC_spawn_thread(pthread_trampoline);
  __ESBMC_num_total_threads++;
  __ESBMC_num_threads_running++;
  __ESBMC_pthread_thread_running[threadid] = 1;
  __ESBMC_pthread_thread_ended[threadid] = 0;
  __ESBMC_pthread_end_values[threadid] = NULL;
  __ESBMC_set_thread_internal_data(threadid, startdata);

  // pthread_t is actually an unsigned long int; identify a thread using just
  // its thread number.
  *thread = threadid;

  __ESBMC_atomic_end();
  return 0; // We never fail
}

#pragma clang diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-noreturn"
void pthread_exit(void *retval)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  // POSIX.1-2017 pthread_once: a cancelled init_routine leaves the control as
  // if pthread_once was never called. Only the innermost call is undone.
  if (__ESBMC_once_running)
    *__ESBMC_once_running = PTHREAD_ONCE_INIT;

  // POSIX.1-2017 pthread_exit: cleanup handlers run before TSD destructors.
  // They are application code, so the atomic section is released around them
  // and other threads interleave with them (#9434).
  while (pthread_cleanup_enabled && __esbmc_get_cleanup_level() > 0)
  {
    __ESBMC_atomic_end();
    pthread_cleanup_pop(1); // 1 means execute the handler
    __ESBMC_atomic_begin();
  }

  pthread_exec_key_destructors();

  pthread_t threadid = __ESBMC_get_thread_id();
  __ESBMC_pthread_end_values[threadid] = retval;
  __ESBMC_pthread_thread_ended[threadid] = 1;
  __ESBMC_num_threads_running--;
  __ESBMC_release_blocked_threads(__ESBMC_pthread_join_waiters[threadid]);
  __ESBMC_pthread_join_waiters[threadid] = 0;

  // A thread terminating during a search for a deadlock means there's no
  // deadlock or it can be found down a different path. Proof left as exercise
  // to the reader.
  __ESBMC_assume(__ESBMC_blocked_threads_count == 0);
  __ESBMC_atomic_end();

  // Ensure that there is no subsequent execution path
  __ESBMC_assume(0);
}
#pragma clang diagnostic pop

pthread_t pthread_self(void)
{
__ESBMC_HIDE:;
  return __ESBMC_get_thread_id();
}

/** Whether a cancellation point must end the calling thread. Read it in an
 *  atomic section and call pthread_exit after that section: an open one would
 *  keep every other thread from running again. */
_Bool __ESBMC_cancel_pending(void)
{
__ESBMC_HIDE:;
  pthread_t tid = __ESBMC_get_thread_id();
  return __ESBMC_pthread_cancel_used && __ESBMC_pthread_cancel_requested[tid] &&
         __ESBMC_pthread_cancelstate[tid] == PTHREAD_CANCEL_ENABLE;
}

/** Deliver a pending cancellation if cancelstate is PTHREAD_CANCEL_ENABLE. */
void pthread_testcancel(void)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool should_cancel = __ESBMC_cancel_pending();
  __ESBMC_atomic_end();
  if (should_cancel)
    pthread_exit(PTHREAD_CANCELED);
}

/** Send a cancellation request to thread th. */
int pthread_cancel(pthread_t th)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_pthread_cancel_requested[(int)th] = 1;
  __ESBMC_pthread_cancel_used = 1;
  __ESBMC_atomic_end();
  return 0;
}

/** Set the calling thread's cancellability state. */
int pthread_setcancelstate(int state, int *oldstate)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  pthread_t tid = __ESBMC_get_thread_id();
  if (oldstate)
    *oldstate = __ESBMC_pthread_cancelstate[tid];
  __ESBMC_pthread_cancelstate[tid] = state;
  __ESBMC_atomic_end();
  return 0;
}

/** Set the calling thread's cancellation type. */
int pthread_setcanceltype(int type, int *oldtype)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  pthread_t tid = __ESBMC_get_thread_id();
  if (oldtype)
    *oldtype = __ESBMC_pthread_canceltype[tid];
  __ESBMC_pthread_canceltype[tid] = type;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_join_switch(pthread_t thread, void **retval)
{
__ESBMC_HIDE:;
  pthread_testcancel();
  __ESBMC_atomic_begin();

  // Detect whether the target thread has ended or not. If it isn't, mark us as
  // waiting for its completion. That fact can be used for deadlock detection
  // elsewhere.
  _Bool ended = __ESBMC_pthread_thread_ended[(int)thread];
  if (!ended)
  {
    __ESBMC_pthread_join_waiters[(int)thread]++;
    __ESBMC_blocked_threads_count++;
    // If there are now no more threads unblocked, croak.
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in pthread_join");
  }

  // Fetch exit code
  if (retval != NULL)
    *retval = __ESBMC_pthread_end_values[(int)thread];

  // In all circumstances, allow a switch away from this thread to permit
  // deadlock checking,
  __ESBMC_atomic_end();

  // But if this thread is blocked, don't allow for any further execution.
  __ESBMC_assume(ended);

  return 0;
}

int pthread_join_noswitch(pthread_t thread, void **retval)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool cancel = __ESBMC_cancel_pending();
  if (!cancel)
  {
    __ESBMC_assume(__ESBMC_pthread_thread_ended[(int)thread]);
    if (retval)
      *retval = __ESBMC_pthread_end_values[(int)thread];
  }
  __ESBMC_atomic_end();
  if (cancel)
    pthread_exit(PTHREAD_CANCELED);
  return 0;
}

/***************************** Thread attributes ******************************/

/* What a pthread_attr_t holds. A program preprocessed elsewhere brings its own
 * pthread_attr_t, so nothing but its size is assumed: 56 bytes, or 36 where a
 * long has 32 bits. The members are stored one by one, since 36 bytes are not a
 * multiple of the size of this struct. */
struct __ESBMC_thread_attr
{
  void *stack_end;
  size_t stack_size;
  size_t guard_size;
  int priority;
  unsigned char detach_state;
  unsigned char inherit_sched;
  unsigned char scope;
  unsigned char policy;
};

#define __ESBMC_attr(a) ((struct __ESBMC_thread_attr *)(a))

/* The values of Linux, for the checks below. */
enum
{
  __ESBMC_STACK_MIN = 16384, // PTHREAD_STACK_MIN
  __ESBMC_SCHED_OTHER = 0,
  __ESBMC_SCHED_FIFO = 1,
  __ESBMC_SCHED_RR = 2,
  __ESBMC_PRIORITY_MIN = 1, // of SCHED_FIFO and SCHED_RR
  __ESBMC_PRIORITY_MAX = 99
};

int pthread_attr_init(pthread_attr_t *attr)
{
__ESBMC_HIDE:;
  struct __ESBMC_thread_attr *a = __ESBMC_attr(attr);
  a->stack_end = NULL;
  // The default sizes depend on the system.
  size_t stack_size = nondet_ulong();
  __ESBMC_assume(stack_size >= __ESBMC_STACK_MIN);
  a->stack_size = stack_size;
  a->guard_size = nondet_ulong();
  a->priority = 0;
  a->detach_state = PTHREAD_CREATE_JOINABLE;
  a->inherit_sched = PTHREAD_INHERIT_SCHED;
  a->scope = PTHREAD_SCOPE_SYSTEM;
  a->policy = __ESBMC_SCHED_OTHER;
  return 0;
}

int pthread_attr_destroy(pthread_attr_t *attr)
{
__ESBMC_HIDE:;
  return 0;
}

int pthread_attr_setdetachstate(pthread_attr_t *attr, int state)
{
__ESBMC_HIDE:;
  if (state != PTHREAD_CREATE_JOINABLE && state != PTHREAD_CREATE_DETACHED)
    return EINVAL;
  __ESBMC_attr(attr)->detach_state = state;
  return 0;
}

int pthread_attr_getdetachstate(const pthread_attr_t *attr, int *state)
{
__ESBMC_HIDE:;
  *state = __ESBMC_attr(attr)->detach_state;
  return 0;
}

int pthread_attr_setguardsize(pthread_attr_t *attr, size_t size)
{
__ESBMC_HIDE:;
  __ESBMC_attr(attr)->guard_size = size;
  return 0;
}

int pthread_attr_getguardsize(const pthread_attr_t *attr, size_t *size)
{
__ESBMC_HIDE:;
  *size = __ESBMC_attr(attr)->guard_size;
  return 0;
}

int pthread_attr_setinheritsched(pthread_attr_t *attr, int inherit)
{
__ESBMC_HIDE:;
  if (inherit != PTHREAD_INHERIT_SCHED && inherit != PTHREAD_EXPLICIT_SCHED)
    return EINVAL;
  __ESBMC_attr(attr)->inherit_sched = inherit;
  return 0;
}

int pthread_attr_getinheritsched(
  const pthread_attr_t *__restrict attr,
  int *__restrict inherit)
{
__ESBMC_HIDE:;
  *inherit = __ESBMC_attr(attr)->inherit_sched;
  return 0;
}

int pthread_attr_setschedpolicy(pthread_attr_t *attr, int policy)
{
__ESBMC_HIDE:;
  if (
    policy != __ESBMC_SCHED_OTHER && policy != __ESBMC_SCHED_FIFO &&
    policy != __ESBMC_SCHED_RR)
    return EINVAL;
  __ESBMC_attr(attr)->policy = policy;
  return 0;
}

int pthread_attr_getschedpolicy(
  const pthread_attr_t *__restrict attr,
  int *__restrict policy)
{
__ESBMC_HIDE:;
  *policy = __ESBMC_attr(attr)->policy;
  return 0;
}

/* The priority is the only member of a sched_param, but its name differs
 * between versions of glibc. */
int pthread_attr_setschedparam(
  pthread_attr_t *__restrict attr,
  const struct sched_param *__restrict param)
{
__ESBMC_HIDE:;
  int priority = *(const int *)param;
  _Bool other = __ESBMC_attr(attr)->policy == __ESBMC_SCHED_OTHER;
  if (
    priority < (other ? 0 : __ESBMC_PRIORITY_MIN) ||
    priority > (other ? 0 : __ESBMC_PRIORITY_MAX))
    return EINVAL;
  __ESBMC_attr(attr)->priority = priority;
  return 0;
}

int pthread_attr_getschedparam(
  const pthread_attr_t *__restrict attr,
  struct sched_param *__restrict param)
{
__ESBMC_HIDE:;
  *(int *)param = __ESBMC_attr(attr)->priority;
  return 0;
}

int pthread_attr_setscope(pthread_attr_t *attr, int scope)
{
__ESBMC_HIDE:;
  // Linux knows no other scope.
  if (scope == PTHREAD_SCOPE_PROCESS)
    return ENOTSUP;
  return scope == PTHREAD_SCOPE_SYSTEM ? 0 : EINVAL;
}

int pthread_attr_getscope(
  const pthread_attr_t *__restrict attr,
  int *__restrict scope)
{
__ESBMC_HIDE:;
  *scope = __ESBMC_attr(attr)->scope;
  return 0;
}

int pthread_attr_setstacksize(pthread_attr_t *attr, size_t size)
{
__ESBMC_HIDE:;
  if (size < __ESBMC_STACK_MIN)
    return EINVAL;
  __ESBMC_attr(attr)->stack_size = size;
  return 0;
}

int pthread_attr_getstacksize(
  const pthread_attr_t *__restrict attr,
  size_t *__restrict size)
{
__ESBMC_HIDE:;
  *size = __ESBMC_attr(attr)->stack_size;
  return 0;
}

int pthread_attr_setstackaddr(pthread_attr_t *attr, void *end)
{
__ESBMC_HIDE:;
  __ESBMC_attr(attr)->stack_end = end;
  return 0;
}

int pthread_attr_getstackaddr(
  const pthread_attr_t *__restrict attr,
  void **__restrict end)
{
__ESBMC_HIDE:;
  *end = __ESBMC_attr(attr)->stack_end;
  return 0;
}

int pthread_attr_setstack(pthread_attr_t *attr, void *start, size_t size)
{
__ESBMC_HIDE:;
  if (size < __ESBMC_STACK_MIN)
    return EINVAL;
  __ESBMC_attr(attr)->stack_size = size;
  __ESBMC_attr(attr)->stack_end = (char *)start + size;
  return 0;
}

int pthread_attr_getstack(
  const pthread_attr_t *__restrict attr,
  void **__restrict start,
  size_t *__restrict size)
{
__ESBMC_HIDE:;
  char *end = __ESBMC_attr(attr)->stack_end;
  *size = __ESBMC_attr(attr)->stack_size;
  *start = end ? end - *size : NULL;
  return 0;
}

/************************* Mutex manipulation routines ************************/

/* Set once a program asks for a mutex kind that has to know who the owner is.
 * Every access to the owner, depth and kind fields below -- and to the
 * attribute pointer in pthread_mutex_init -- is short-circuited by this flag,
 * so a program that never calls pthread_mutexattr_settype keeps the plain
 * boolean-lock model verbatim. That matters: symex resolves the may-null
 * attribute pointer whenever pthread_mutex_init reads it, which poisons
 * MPOR's dependency relation and tripled the interleavings explored on
 * regression/esbmc-unix/github_6474 (3s -> 25s). */
static _Bool __ESBMC_mutex_owner_tracking = 0;

int pthread_mutexattr_init(pthread_mutexattr_t *attr)
{
__ESBMC_HIDE:;
  // PTHREAD_MUTEX_DEFAULT, PTHREAD_PROCESS_PRIVATE, PTHREAD_MUTEX_STALLED and
  // PTHREAD_PRIO_NONE
  attr->__align = 0;
  return 0;
}

int pthread_mutexattr_destroy(pthread_mutexattr_t *attr)
{
__ESBMC_HIDE:;
  return 0;
}

int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int kind)
{
__ESBMC_HIDE:;
  if (
    kind != PTHREAD_MUTEX_NORMAL && kind != PTHREAD_MUTEX_RECURSIVE &&
    kind != PTHREAD_MUTEX_ERRORCHECK && kind != PTHREAD_MUTEX_ADAPTIVE_NP)
    return EINVAL;
  if (kind == PTHREAD_MUTEX_RECURSIVE || kind == PTHREAD_MUTEX_ERRORCHECK)
    __ESBMC_mutex_owner_tracking = 1;
  __ESBMC_mutexattr_set(*attr, __ESBMC_MUTEXATTR_KIND, kind);
  return 0;
}

int pthread_mutexattr_gettype(const pthread_mutexattr_t *attr, int *kind)
{
__ESBMC_HIDE:;
  *kind = __ESBMC_mutexattr_get(*attr, __ESBMC_MUTEXATTR_KIND);
  return 0;
}

int pthread_mutexattr_getpshared(
  const pthread_mutexattr_t *__restrict attr,
  int *__restrict pshared)
{
__ESBMC_HIDE:;
  *pshared = __ESBMC_mutexattr_get(*attr, __ESBMC_MUTEXATTR_PSHARED);
  return 0;
}

int pthread_mutexattr_setpshared(pthread_mutexattr_t *attr, int pshared)
{
__ESBMC_HIDE:;
  if (pshared != PTHREAD_PROCESS_PRIVATE && pshared != PTHREAD_PROCESS_SHARED)
    return EINVAL;
  __ESBMC_mutexattr_set(*attr, __ESBMC_MUTEXATTR_PSHARED, pshared);
  return 0;
}

/* What the model of a mutex does not depend on is still kept, so that a program
 * reads what it set. The numbers are those of Linux. */
int pthread_mutexattr_getrobust(const pthread_mutexattr_t *attr, int *robust)
{
__ESBMC_HIDE:;
  *robust = __ESBMC_mutexattr_get(*attr, __ESBMC_MUTEXATTR_ROBUST);
  return 0;
}

int pthread_mutexattr_setrobust(pthread_mutexattr_t *attr, int robust)
{
__ESBMC_HIDE:;
  // PTHREAD_MUTEX_STALLED or PTHREAD_MUTEX_ROBUST
  if (robust != 0 && robust != 1)
    return EINVAL;
  __ESBMC_mutexattr_set(*attr, __ESBMC_MUTEXATTR_ROBUST, robust);
  return 0;
}

int pthread_mutexattr_getprotocol(
  const pthread_mutexattr_t *__restrict attr,
  int *__restrict protocol)
{
__ESBMC_HIDE:;
  *protocol = __ESBMC_mutexattr_get(*attr, __ESBMC_MUTEXATTR_PROTOCOL);
  return 0;
}

int pthread_mutexattr_setprotocol(pthread_mutexattr_t *attr, int protocol)
{
__ESBMC_HIDE:;
  // PTHREAD_PRIO_NONE, PTHREAD_PRIO_INHERIT or PTHREAD_PRIO_PROTECT
  if (protocol < 0 || protocol > 2)
    return EINVAL;
  __ESBMC_mutexattr_set(*attr, __ESBMC_MUTEXATTR_PROTOCOL, protocol);
  return 0;
}

int pthread_mutexattr_getprioceiling(
  const pthread_mutexattr_t *__restrict attr,
  int *__restrict ceiling)
{
__ESBMC_HIDE:;
  int priority = __ESBMC_mutexattr_get(*attr, __ESBMC_MUTEXATTR_CEILING);
  // Unless set, the lowest priority of SCHED_FIFO.
  *ceiling = priority ? priority : 1;
  return 0;
}

int pthread_mutexattr_setprioceiling(pthread_mutexattr_t *attr, int ceiling)
{
__ESBMC_HIDE:;
  // The priorities of SCHED_FIFO.
  if (ceiling < 1 || ceiling > 99)
    return EINVAL;
  __ESBMC_mutexattr_set(*attr, __ESBMC_MUTEXATTR_CEILING, ceiling);
  return 0;
}

/* Reset the state a mutex carries independently of its kind. Shared by
 * pthread_mutex_init and the lazy PTHREAD_MUTEX_INITIALIZER path, which must
 * not clobber a kind an earlier pthread_mutex_init recorded. */
static void __ESBMC_mutex_clear(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_mutex_lock_field(*mutex) = 0;
  // Re-initialising a contended mutex frees it, so release rather than drop.
  __ESBMC_release_blocked_threads(__ESBMC_mutex_waiters(*mutex));
  __ESBMC_mutex_waiters(*mutex) = 0;
  __ESBMC_mutex_owner_field(*mutex) = 0;
  __ESBMC_mutex_depth_field(*mutex) = 0;
  __ESBMC_atomic_end();
}

int pthread_mutex_init(
  pthread_mutex_t *mutex,
  const pthread_mutexattr_t *mutexattr)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_mutex_clear(mutex);
  int kind = PTHREAD_MUTEX_DEFAULT;
  if (__ESBMC_mutex_owner_tracking && mutexattr)
    kind = __ESBMC_mutexattr_get(*mutexattr, __ESBMC_MUTEXATTR_KIND);
  __ESBMC_mutex_kind_field(*mutex) = kind;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_mutex_initializer(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  // check whether this mutex has been initialized via
  // PTHREAD_MUTEX_INITIALIZER
  __ESBMC_atomic_begin();
  if (__ESBMC_mutex_lock_field(*mutex) == 0)
    __ESBMC_mutex_clear(mutex);
  __ESBMC_atomic_end();
  return 0;
}

/* Distinguished __ESBMC_mutex_relock result: the calling thread does not
 * already hold the mutex, so the caller must take its normal path. */
#define __ESBMC_MUTEX_NOT_HELD_BY_SELF (-1)

/* Outcome of re-locking a mutex the calling thread already holds: 0 once the
 * nesting depth has been bumped (PTHREAD_MUTEX_RECURSIVE), EDEADLK for
 * PTHREAD_MUTEX_ERRORCHECK, and __ESBMC_MUTEX_NOT_HELD_BY_SELF otherwise --
 * a PTHREAD_MUTEX_NORMAL relock really is a self-deadlock, so the caller
 * models it as ordinary contention. */
static int __ESBMC_mutex_relock(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  if (
    !__ESBMC_mutex_owner_tracking || __ESBMC_mutex_lock_field(*mutex) != 1 ||
    __ESBMC_mutex_owner_field(*mutex) != (int)__ESBMC_get_thread_id())
    return __ESBMC_MUTEX_NOT_HELD_BY_SELF;

  int kind = __ESBMC_mutex_kind_field(*mutex);
  if (kind == PTHREAD_MUTEX_ERRORCHECK)
    return EDEADLK;
  if (kind != PTHREAD_MUTEX_RECURSIVE)
    return __ESBMC_MUTEX_NOT_HELD_BY_SELF;

  __ESBMC_mutex_depth_field(*mutex)++;
  return 0;
}

/* Record the acquisition so that a later relock can be attributed. */
static void __ESBMC_mutex_acquire(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_mutex_lock_field(*mutex) = 1;
  if (__ESBMC_mutex_owner_tracking)
  {
    __ESBMC_mutex_owner_field(*mutex) = (int)__ESBMC_get_thread_id();
    __ESBMC_mutex_depth_field(*mutex) = 1;
  }
}

/* Drop one nesting level. Returns whether the mutex is now free, in which
 * case the caller is responsible for waking the threads blocked on it. */
static _Bool __ESBMC_mutex_release(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  if (__ESBMC_mutex_owner_tracking && __ESBMC_mutex_depth_field(*mutex) > 1)
  {
    __ESBMC_mutex_depth_field(*mutex)--;
    return 0;
  }
  __ESBMC_mutex_lock_field(*mutex) = 0;
  return 1;
}

/* An errorcheck or recursive mutex reports EPERM when the caller does not own
 * it, which includes unlocking a mutex nobody holds (POSIX
 * pthread_mutex_unlock). Using a destroyed mutex is undefined: denying it would
 * leave a recursive one at -1, where the next lock prunes the path. */
static _Bool __ESBMC_mutex_unlock_denied(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  return __ESBMC_mutex_owner_tracking &&
         (__ESBMC_mutex_kind_field(*mutex) == PTHREAD_MUTEX_ERRORCHECK ||
          (__ESBMC_mutex_kind_field(*mutex) == PTHREAD_MUTEX_RECURSIVE &&
           __ESBMC_mutex_lock_field(*mutex) != -1)) &&
         (__ESBMC_mutex_lock_field(*mutex) != 1 ||
          __ESBMC_mutex_owner_field(*mutex) != (int)__ESBMC_get_thread_id());
}

/* The usage check of the unlock variants below. Unlocking a recursive mutex
 * nobody holds returns EPERM, but is still reported as a likely bug. */
static _Bool __ESBMC_mutex_unlock_allowed(pthread_mutex_t *mutex, _Bool denied)
{
__ESBMC_HIDE:;
  return __ESBMC_mutex_lock_field(*mutex) ||
         (denied &&
          __ESBMC_mutex_kind_field(*mutex) == PTHREAD_MUTEX_ERRORCHECK);
}

/* Every routine below has exactly one __ESBMC_atomic_end on every path: symex
 * decrements the atomic-nesting counter for an ATOMIC_END instruction without
 * consulting the path guard, so returning early out of an atomic block tears
 * that block down for the paths that did not take the early exit. */

int pthread_mutex_lock_noassert(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  pthread_mutex_initializer(mutex);
  int nested = __ESBMC_mutex_relock(mutex);
  _Bool held_by_self = (nested != __ESBMC_MUTEX_NOT_HELD_BY_SELF);
  if (!held_by_self)
  {
    __ESBMC_assume(!__ESBMC_mutex_lock_field(*mutex));
    __ESBMC_mutex_acquire(mutex);
  }
  __ESBMC_atomic_end();
  return held_by_self ? nested : 0;
}

int pthread_mutex_lock_nocheck(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  return pthread_mutex_lock_noassert(mutex);
}

int pthread_mutex_unlock_noassert(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool denied = __ESBMC_mutex_unlock_denied(mutex);
  if (!denied)
    __ESBMC_mutex_release(mutex);
  /* Release must be a switch point: sync-typed fields are not (#9653). */
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return denied ? EPERM : 0;
}

int pthread_mutex_unlock_nocheck(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool denied = __ESBMC_mutex_unlock_denied(mutex);
  __ESBMC_assert(
    __ESBMC_mutex_unlock_allowed(mutex, denied), "must hold lock upon unlock");
  if (!denied)
    __ESBMC_mutex_release(mutex);
  /* Release must be a switch point: sync-typed fields are not (#9653). */
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return denied ? EPERM : 0;
}

int pthread_mutex_lock_check(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  pthread_mutex_initializer(mutex);

  /* Re-locking a mutex we already own is only a deadlock for the default
     kind; a recursive mutex nests and an errorcheck one reports EDEADLK. */
  int nested = __ESBMC_mutex_relock(mutex);
  _Bool held_by_self = (nested != __ESBMC_MUTEX_NOT_HELD_BY_SELF);

  _Bool unlocked = held_by_self || (__ESBMC_mutex_lock_field(*mutex) == 0);

  if (!held_by_self)
  {
    if (unlocked)
    {
      __ESBMC_mutex_acquire(mutex);
    }
    else
    {
      // Deadlock foo
      __ESBMC_mutex_waiters(*mutex)++;
      __ESBMC_blocked_threads_count++;
      // No more threads to run -> croak.
      __ESBMC_assert(
        __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
        "Deadlocked state in pthread_mutex_lock");
    }
  }

  // Switch away for deadlock detection and so forth...
  __ESBMC_atomic_end();

  // ... but don't allow execution further if it was locked.
  __ESBMC_assume(unlocked);

  return held_by_self ? nested : 0;
}

int pthread_mutex_unlock_check(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool denied = __ESBMC_mutex_unlock_denied(mutex);

  __ESBMC_assert(
    __ESBMC_mutex_unlock_allowed(mutex, denied), "must hold lock upon unlock");

  if (!denied && __ESBMC_mutex_release(mutex))
  {
    __ESBMC_release_blocked_threads(__ESBMC_mutex_waiters(*mutex));
    __ESBMC_mutex_waiters(*mutex) = 0;
  }
  /* Release must be a switch point: sync-typed fields are not (#9653). */
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return denied ? EPERM : 0;
}

int pthread_mutex_trylock(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  /* A mutex the caller already owns nests when recursive; otherwise it is
     busy -- trylock never reports EDEADLK. */
  int res = __ESBMC_mutex_relock(mutex);
  if (res != __ESBMC_MUTEX_NOT_HELD_BY_SELF)
  {
    if (res != 0)
      res = EBUSY;
    goto PTHREAD_MUTEX_TRYLOCK_END;
  }

  res = EBUSY;
  if (__ESBMC_mutex_lock_field(*mutex) != 0)
    goto PTHREAD_MUTEX_TRYLOCK_END;

  __ESBMC_mutex_acquire(mutex);
  res = 0;

PTHREAD_MUTEX_TRYLOCK_END:
  __ESBMC_atomic_end();
  return res;
}

// The pthread_mutex_destroy() function shall destroy
// the mutex object referenced by mutex;
// the mutex object becomes, in effect, uninitialized.
int pthread_mutex_destroy_check(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assert(
    __ESBMC_mutex_lock_field(*mutex) != -1,
    "attempt to destroy a previously destroyed mutex");
  // 0 = unlocked, 1 = locked, -1 = destroyed. Destroying a locked mutex is
  // undefined behaviour; only an initialised, unlocked mutex may be destroyed.
  __ESBMC_assert(
    __ESBMC_mutex_lock_field(*mutex) == 0, "attempt to destroy a locked mutex");

  __ESBMC_mutex_lock_field(*mutex) = -1;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_mutex_destroy(pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_mutex_lock_field(*mutex) = -1;
  __ESBMC_release_blocked_threads(__ESBMC_mutex_waiters(*mutex));
  __ESBMC_mutex_waiters(*mutex) = 0;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_rwlock_destroy(pthread_rwlock_t *lock)
{
  return 0;
}

/************************ rwlock mainpulation routines ************************/

/* Lock fields are sync-typed and no switch point, so every acquire yields
 * (#9680). */

int pthread_rwlock_init(
  pthread_rwlock_t *lock,
  const pthread_rwlockattr_t *attr)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_rwlock_readers(lock) = 0;
  __ESBMC_rwlock_writer(lock) = 0;
  __ESBMC_release_blocked_threads(__ESBMC_rwlock_waiters(lock));
  __ESBMC_rwlock_waiters(lock) = 0;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_rwlock_rdlock(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assume(!__ESBMC_rwlock_writer(lock));
  __ESBMC_rwlock_readers(lock)++;
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return 0;
}

int pthread_rwlock_rdlock_check(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  _Bool acquired = !__ESBMC_rwlock_writer(lock);

  if (acquired)
  {
    __ESBMC_rwlock_readers(lock)++;
    __ESBMC_yield();
  }
  else
  {
    __ESBMC_rwlock_waiters(lock)++;
    __ESBMC_blocked_threads_count++;
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in pthread_rwlock_rdlock");
  }

  __ESBMC_atomic_end();

  __ESBMC_assume(acquired);

  return 0;
}

int pthread_rwlock_tryrdlock(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  int res = EBUSY;
  if (!__ESBMC_rwlock_writer(lock))
  {
    __ESBMC_rwlock_readers(lock)++;
    __ESBMC_yield();
    res = 0;
  }
  __ESBMC_atomic_end();
  return res;
}

int pthread_rwlock_trywrlock(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  int res = EBUSY;
  if (!(__ESBMC_rwlock_writer(lock) || __ESBMC_rwlock_readers(lock)))
  {
    __ESBMC_rwlock_writer(lock) = 1;
    __ESBMC_yield();
    res = 0;
  }
  __ESBMC_atomic_end();
  return res;
}

int pthread_rwlock_unlock(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  if (__ESBMC_rwlock_writer(lock))
    __ESBMC_rwlock_writer(lock) = 0;
  else if (__ESBMC_rwlock_readers(lock) > 0)
    __ESBMC_rwlock_readers(lock)--;

  /* A reader blocks only behind a writer and a writer excludes readers, so a
   * fully free lock is exactly when every registered waiter could proceed. */
  if (!__ESBMC_rwlock_writer(lock) && !__ESBMC_rwlock_readers(lock))
  {
    __ESBMC_release_blocked_threads(__ESBMC_rwlock_waiters(lock));
    __ESBMC_rwlock_waiters(lock) = 0;
  }
  /* Release must be a switch point: sync-typed fields are not (#9653). */
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return 0;
}

int pthread_rwlock_wrlock(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assume(
    !(__ESBMC_rwlock_writer(lock) || __ESBMC_rwlock_readers(lock)));
  __ESBMC_rwlock_writer(lock) = 1;
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return 0;
}

int pthread_rwlock_wrlock_check(pthread_rwlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  _Bool acquired =
    !(__ESBMC_rwlock_writer(lock) || __ESBMC_rwlock_readers(lock));

  if (acquired)
  {
    __ESBMC_rwlock_writer(lock) = 1;
    __ESBMC_yield();
  }
  else
  {
    __ESBMC_rwlock_waiters(lock)++;
    __ESBMC_blocked_threads_count++;
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in pthread_rwlock_wrlock");
  }

  __ESBMC_atomic_end();

  __ESBMC_assume(acquired);

  return 0;
}

/* An attribute object of a read-write lock or a condition variable keeps
 * whether it is shared between processes in the lowest bit of __align, and the
 * preferred side or the clock above it. */
#define __ESBMC_attr_pshared(a) ((a)->__align & 1)
#define __ESBMC_attr_other(a) ((a)->__align >> 1)

int pthread_rwlockattr_init(pthread_rwlockattr_t *attr)
{
__ESBMC_HIDE:;
  // PTHREAD_PROCESS_PRIVATE and PTHREAD_RWLOCK_PREFER_READER_NP
  attr->__align = 0;
  return 0;
}

int pthread_rwlockattr_destroy(pthread_rwlockattr_t *attr)
{
__ESBMC_HIDE:;
  return 0;
}

int pthread_rwlockattr_getpshared(
  const pthread_rwlockattr_t *__restrict attr,
  int *__restrict pshared)
{
__ESBMC_HIDE:;
  *pshared = __ESBMC_attr_pshared(attr);
  return 0;
}

int pthread_rwlockattr_setpshared(pthread_rwlockattr_t *attr, int pshared)
{
__ESBMC_HIDE:;
  if (pshared != PTHREAD_PROCESS_PRIVATE && pshared != PTHREAD_PROCESS_SHARED)
    return EINVAL;
  attr->__align = __ESBMC_attr_other(attr) * 2 + pshared;
  return 0;
}

int pthread_rwlockattr_getkind_np(
  const pthread_rwlockattr_t *__restrict attr,
  int *__restrict kind)
{
__ESBMC_HIDE:;
  *kind = __ESBMC_attr_other(attr);
  return 0;
}

int pthread_rwlockattr_setkind_np(pthread_rwlockattr_t *attr, int kind)
{
__ESBMC_HIDE:;
  // glibc: the reader, the writer, or the writer without recursion
  if (kind < 0 || kind > 2)
    return EINVAL;
  attr->__align = kind * 2 + __ESBMC_attr_pshared(attr);
  return 0;
}

// POSIX timed locks: a lock that can be taken at once is taken; otherwise the
// wait either succeeds before the timeout or fails with ETIMEDOUT.
int pthread_mutex_timedlock(
  pthread_mutex_t *__restrict mutex,
  const struct timespec *__restrict abstime)
{
__ESBMC_HIDE:;
  if (pthread_mutex_trylock(mutex) == 0)
    return 0;
  if (nondet_bool())
    return ETIMEDOUT;
  return pthread_mutex_lock(mutex);
}

int pthread_rwlock_timedrdlock(
  pthread_rwlock_t *__restrict lock,
  const struct timespec *__restrict abstime)
{
__ESBMC_HIDE:;
  if (pthread_rwlock_tryrdlock(lock) == 0)
    return 0;
  if (nondet_bool())
    return ETIMEDOUT;
  return pthread_rwlock_rdlock(lock);
}

int pthread_rwlock_timedwrlock(
  pthread_rwlock_t *__restrict lock,
  const struct timespec *__restrict abstime)
{
__ESBMC_HIDE:;
  if (pthread_rwlock_trywrlock(lock) == 0)
    return 0;
  if (nondet_bool())
    return ETIMEDOUT;
  return pthread_rwlock_wrlock(lock);
}

/************************ barrier mainpulation routines ***********************/

int pthread_barrierattr_init(pthread_barrierattr_t *attr)
{
__ESBMC_HIDE:;
  attr->__align = PTHREAD_PROCESS_PRIVATE;
  return 0;
}

int pthread_barrierattr_destroy(pthread_barrierattr_t *attr)
{
  return 0;
}

int pthread_barrierattr_getpshared(
  const pthread_barrierattr_t *attr,
  int *pshared)
{
__ESBMC_HIDE:;
  *pshared = attr->__align;
  return 0;
}

int pthread_barrierattr_setpshared(pthread_barrierattr_t *attr, int pshared)
{
__ESBMC_HIDE:;
  if (pshared != PTHREAD_PROCESS_PRIVATE && pshared != PTHREAD_PROCESS_SHARED)
    return EINVAL;
  attr->__align = pshared;
  return 0;
}

int pthread_barrier_init(
  pthread_barrier_t *barrier,
  const pthread_barrierattr_t *attr,
  unsigned int count)
{
__ESBMC_HIDE:;
  if (count == 0)
    return EINVAL;

  __ESBMC_atomic_begin();
  __ESBMC_barrier_count(barrier) = count;
  __ESBMC_barrier_arrived(barrier) = 0;
  __ESBMC_barrier_generation(barrier) = 0;
  __ESBMC_release_blocked_threads(__ESBMC_barrier_waiters(barrier));
  __ESBMC_barrier_waiters(barrier) = 0;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_barrier_destroy(pthread_barrier_t *barrier)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assert(
    __ESBMC_barrier_arrived(barrier) == 0,
    "attempt to destroy a barrier with waiting threads");
  __ESBMC_barrier_count(barrier) = 0;
  __ESBMC_atomic_end();
  return 0;
}

static int
__ESBMC_barrier_wait_impl(pthread_barrier_t *barrier, _Bool deadlock_check)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  unsigned int generation = __ESBMC_barrier_generation(barrier);
  int res = 0;

  __ESBMC_barrier_arrived(barrier)++;

  if (__ESBMC_barrier_arrived(barrier) == __ESBMC_barrier_count(barrier))
  {
    // Last to arrive: open the barrier and let this round's waiters through.
    __ESBMC_barrier_arrived(barrier) = 0;
    __ESBMC_barrier_generation(barrier)++;
    __ESBMC_release_blocked_threads(__ESBMC_barrier_waiters(barrier));
    __ESBMC_barrier_waiters(barrier) = 0;
    res = PTHREAD_BARRIER_SERIAL_THREAD;
  }
  else
  {
    // Barrier fields are sync-typed, so no switch point occurs here (#9648).
    __ESBMC_yield();
    __ESBMC_barrier_waiters(barrier)++;
    __ESBMC_blocked_threads_count++;
    if (deadlock_check)
      __ESBMC_assert(
        __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
        "Deadlocked state in pthread_barrier_wait");
  }

  __ESBMC_atomic_end();

  // Only schedules in which this thread's round has since completed continue.
  __ESBMC_assume(__ESBMC_barrier_generation(barrier) != generation);

  return res;
}

int pthread_barrier_wait(pthread_barrier_t *barrier)
{
__ESBMC_HIDE:;
  return __ESBMC_barrier_wait_impl(barrier, 0);
}

int pthread_barrier_wait_check(pthread_barrier_t *barrier)
{
__ESBMC_HIDE:;
  return __ESBMC_barrier_wait_impl(barrier, 1);
}

/*********************** spinlock mainpulation routines ***********************/

int pthread_spin_init(pthread_spinlock_t *lock, int pshared)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_spin_lock_field(lock) = 0;
  __ESBMC_release_blocked_threads(__ESBMC_spin_waiters(lock));
  __ESBMC_spin_waiters(lock) = 0;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_spin_destroy(pthread_spinlock_t *lock)
{
  return 0;
}

static int
__ESBMC_spin_lock_impl(pthread_spinlock_t *lock, _Bool deadlock_check)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  _Bool acquired = (__ESBMC_spin_lock_field(lock) == 0);

  if (acquired)
  {
    __ESBMC_spin_lock_field(lock) = 1;
  }
  else
  {
    // A spinning thread never yields, so every thread spinning at once is a
    // deadlock exactly as it is for a blocking mutex.
    __ESBMC_spin_waiters(lock)++;
    __ESBMC_blocked_threads_count++;
    if (deadlock_check)
      __ESBMC_assert(
        __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
        "Deadlocked state in pthread_spin_lock");
  }

  __ESBMC_atomic_end();

  __ESBMC_assume(acquired);

  return 0;
}

int pthread_spin_lock(pthread_spinlock_t *lock)
{
__ESBMC_HIDE:;
  return __ESBMC_spin_lock_impl(lock, 0);
}

int pthread_spin_lock_check(pthread_spinlock_t *lock)
{
__ESBMC_HIDE:;
  return __ESBMC_spin_lock_impl(lock, 1);
}

int pthread_spin_trylock(pthread_spinlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();

  int res = EBUSY;
  if (__ESBMC_spin_lock_field(lock) == 0)
  {
    __ESBMC_spin_lock_field(lock) = 1;
    res = 0;
  }

  __ESBMC_atomic_end();
  return res;
}

int pthread_spin_unlock(pthread_spinlock_t *lock)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assert(
    __ESBMC_spin_lock_field(lock), "must hold spinlock upon unlock");
  __ESBMC_spin_lock_field(lock) = 0;
  __ESBMC_release_blocked_threads(__ESBMC_spin_waiters(lock));
  __ESBMC_spin_waiters(lock) = 0;
  /* Release must be a switch point: sync-typed fields are not (#9653). */
  __ESBMC_yield();
  __ESBMC_atomic_end();
  return 0;
}

/************************ condvar mainpulation routines ***********************/

// The pthread_cond_broadcast() function shall unblock
// all threads currently blocked on the specified condition
// variable cond.
int pthread_cond_broadcast(pthread_cond_t *cond)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_cond_lock_field(*cond) = 0;
  __ESBMC_atomic_end();

  return 0;
}

int pthread_condattr_init(pthread_condattr_t *attr)
{
__ESBMC_HIDE:;
  // PTHREAD_PROCESS_PRIVATE and CLOCK_REALTIME
  attr->__align = 0;
  return 0;
}

int pthread_condattr_destroy(pthread_condattr_t *attr)
{
__ESBMC_HIDE:;
  return 0;
}

int pthread_condattr_getpshared(
  const pthread_condattr_t *__restrict attr,
  int *__restrict pshared)
{
__ESBMC_HIDE:;
  *pshared = __ESBMC_attr_pshared(attr);
  return 0;
}

int pthread_condattr_setpshared(pthread_condattr_t *attr, int pshared)
{
__ESBMC_HIDE:;
  if (pshared != PTHREAD_PROCESS_PRIVATE && pshared != PTHREAD_PROCESS_SHARED)
    return EINVAL;
  attr->__align = __ESBMC_attr_other(attr) * 2 + pshared;
  return 0;
}

int pthread_condattr_getclock(
  const pthread_condattr_t *__restrict attr,
  __clockid_t *__restrict clock)
{
__ESBMC_HIDE:;
  *clock = __ESBMC_attr_other(attr);
  return 0;
}

int pthread_condattr_setclock(pthread_condattr_t *attr, __clockid_t clock)
{
__ESBMC_HIDE:;
  // glibc: no other clock, and none that measures CPU time
  if (clock != CLOCK_REALTIME && clock != CLOCK_MONOTONIC)
    return EINVAL;
  attr->__align = clock * 2 + __ESBMC_attr_pshared(attr);
  return 0;
}

int pthread_cond_init(
  pthread_cond_t *cond,
  __const pthread_condattr_t *cond_attr)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_cond_lock_field(*cond) = 0;
  __ESBMC_atomic_end();
  return 0;
}

int pthread_cond_destroy(pthread_cond_t *__cond)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_cond_lock_field(*__cond) = 0;
  __ESBMC_atomic_end();
  return 0;
}

extern int pthread_cond_signal(pthread_cond_t *__cond)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_cond_lock_field(*__cond) = 0;
  __ESBMC_atomic_end();
  return 0;
}

static void
do_pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex, _Bool assrt)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  {
    pthread_t _ctid = __ESBMC_get_thread_id();
    _Bool _cancel = __ESBMC_pthread_cancel_requested[_ctid] &&
                    __ESBMC_pthread_cancelstate[_ctid] == PTHREAD_CANCEL_ENABLE;
    if (_cancel)
      __ESBMC_mutex_clear(mutex);
    __ESBMC_atomic_end();
    if (_cancel)
      pthread_exit(PTHREAD_CANCELED);
  }
  __ESBMC_atomic_begin();

  if (assrt)
    __ESBMC_assert(
      __ESBMC_mutex_lock_field(*mutex),
      "caller must hold pthread mutex lock in pthread_cond_wait");

  // Unlock mutex; register us as waiting on condvar; context switch.
  // The mutex is dropped outright rather than by one nesting level: waiting
  // on a recursive mutex is undefined behaviour (POSIX pthread_cond_wait).
  __ESBMC_mutex_clear(mutex);
  __ESBMC_cond_lock_field(*cond) = 1;

  // Technically in the gap below, we are blocked. So mark ourselves thus. If
  // all other threads are (or become) blocked, then deadlock occurred, which
  // this helps detect.
  __ESBMC_blocked_threads_count++;
  // No more threads to run -> croak.
  if (assrt)
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in pthread_cond_wait");

  __ESBMC_atomic_end();

  // Other thread activity to happen in this gap

  __ESBMC_atomic_begin();

  // Have we been signalled?
  _Bool signalled = __ESBMC_cond_lock_field(*cond) == 0;

  /**
   * NOTE:
   *
   * When using condition variables there is always a boolean predicate
   * involving shared variables associated with each condition wait that
   * is true if the thread should proceed.
   *
   * Spurious wakeups from the pthread_cond_wait() or pthread_cond_timedwait()
   * functions may occur. Since the return from pthread_cond_wait() or
   * pthread_cond_timedwait() does not imply anything about the value of this
   * predicate, the predicate should be re-evaluated upon such return.
   *
   */
  _Bool spurious_wakeup = nondet_bool();
  signalled |= spurious_wakeup;

  // Don't consider any other interleavings aside from the ones where we've
  // been signalled. As with mutexes, we should discard this trace and look
  // for one where we /have/ been signalled instead. There's no use in
  // switching away from this thread and looking for deadlock; if that's
  // reachable, it'll be found by the context switch earlier in this function.
  __ESBMC_assume(signalled);
  // We're no longer blocked.
  __ESBMC_blocked_threads_count--;

  __ESBMC_atomic_end();

  // You're permitted to signal a condvar while you hold its mutex, so we have
  // to allow a context switch before reaquiring the mutex to handle that
  // situation
  pthread_mutex_lock(mutex);

  return;
}

int pthread_cond_wait_nocheck(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  do_pthread_cond_wait(cond, mutex, 0);
  return 0;
}

int pthread_cond_wait_check(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
__ESBMC_HIDE:;
  do_pthread_cond_wait(cond, mutex, 1);
  return 0;
}

// There is no clock to compare abstime against, so the timeout may come at
// any time. The mutex is held on return in either case (POSIX
// pthread_cond_timedwait).
int pthread_cond_timedwait(
  pthread_cond_t *__restrict cond,
  pthread_mutex_t *__restrict mutex,
  const struct timespec *__restrict abstime)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return ETIMEDOUT;
  return pthread_cond_wait(cond, mutex);
}

/************************ key mainpulation routines ***********************/

// The pthread_key_create() function shall create a thread-specific
// data key visible to all threads in the process.
// source: https://linux.die.net/man/3/pthread_key_create
int pthread_key_create(pthread_key_t *key, void (*destructor)(void *))
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_assert(
    key != NULL,
    "In pthread_key_create, key parameter must be different than NULL.");
  int result = EAGAIN;
  if (__ESBMC_next_thread_key < __ESBMC_TSD_KEYS_MAX)
  {
    __ESBMC_thread_key_destructors[__ESBMC_next_thread_key] = destructor;
    // store the newly created key value at *key
    *key = __ESBMC_next_thread_key++;
    result = 0;
  }
  __ESBMC_atomic_end();
  return result;
}

// POSIX pthread_key_delete: the destructor of a deleted key is no longer called
// at thread exit. Values already bound stay in place, which is harmless since
// using a deleted key is undefined.
int pthread_key_delete(pthread_key_t key)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  int result = EINVAL;
  if (key < __ESBMC_next_thread_key)
  {
    __ESBMC_thread_key_destructors[key] = NULL;
    result = 0;
  }
  __ESBMC_atomic_end();
  return result;
}

// The pthread_getspecific() function shall return
// the value currently bound to the specified key
// on behalf of the calling thread.
// source: https://linux.die.net/man/3/pthread_getspecific
void *pthread_getspecific(pthread_key_t key)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  // If no thread-specific data value is associated with key,
  // then the value NULL shall be returned.
  void *result = NULL;
  if (key < __ESBMC_next_thread_key)
    result = __ESBMC_pthread_tsd[tsd_index(key)];
  __ESBMC_atomic_end();
  // No errors are returned from pthread_getspecific().
  return result;
}

// The pthread_setspecific() function shall associate
// a thread-specific value with a key obtained via
// a previous call to pthread_key_create().
// source: https://linux.die.net/man/3/pthread_setspecific
int pthread_setspecific(pthread_key_t key, const void *value)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_pthread_tsd[tsd_index(key)] = (void *)value;
  __ESBMC_atomic_end();
  // A NULL value is valid; POSIX's only mandatory error is ENOMEM.
  return 0;
}

// The pthread_equal() function compares two thread identifiers.
// source: https://man7.org/linux/man-pages/man3/pthread_equal.3.html
int pthread_equal(pthread_t tid1, pthread_t tid2)
{
__ESBMC_HIDE:;
  // If the two thread IDs are equal,
  // it returns a nonzero value;
  // otherwise, it returns 0.
  __ESBMC_atomic_begin();
  _Bool res = tid1 == tid2;
  __ESBMC_atomic_end();
  // This function always succeeds.
  return res;
}

/************************ once routine ***********************/

#define __ESBMC_ONCE_RUNNING 1
#define __ESBMC_ONCE_DONE 2

// Exactly one caller runs init_routine; every other caller returns only after
// it has completed (POSIX pthread_once).
int pthread_once(pthread_once_t *once_control, void (*init_routine)(void))
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool run = *once_control == PTHREAD_ONCE_INIT;
  if (run)
    *once_control = __ESBMC_ONCE_RUNNING;
  __ESBMC_atomic_end();

  if (run)
  {
    pthread_once_t *outer = __ESBMC_once_running;
    __ESBMC_once_running = once_control;
    init_routine();
    __ESBMC_once_running = outer;
    __ESBMC_atomic_begin();
    *once_control = __ESBMC_ONCE_DONE;
    __ESBMC_atomic_end();
  }
  else
  {
    // Atomic so that --data-races-check --partial-order, which takes an
    // atomic section's accesses not to race, sees no race on once_control.
    __ESBMC_atomic_begin();
    __ESBMC_assume(*once_control == __ESBMC_ONCE_DONE);
    __ESBMC_atomic_end();
  }

  return 0;
}

/************************ detach routine ***********************/

// The pthread_detach() function marks the thread identified by thread
// as detached.  When a detached thread terminates, its resources are
// automatically released back to the system without the need for
// another thread to join with the terminated thread.
// source: https://man7.org/linux/man-pages/man3/pthread_detach.3.html
int pthread_detach(pthread_t threadid)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  int result = 0;
  // This assert also checks whether this thread is not a joinable thread.
  __ESBMC_assert(
    !__ESBMC_pthread_thread_detach[threadid],
    "Attempting to detach an already detached thread results in unspecified "
    "behavior");
  if (
    __ESBMC_pthread_thread_ended[threadid] ||
    threadid > __ESBMC_num_total_threads)
    result = ESRCH; // No thread with the ID thread could be found.
  else
    __ESBMC_pthread_thread_detach[threadid] = 1;
  __ESBMC_atomic_end();
  return result; // no error occurred
}

/**
 * Push a cleanup handler onto the current thread's cleanup stack.
 *
 * This function registers a cleanup handler function along with its argument
 * to be called later if pthread_cleanup_pop is invoked with execute != 0.
 *
 * The cleanup handlers are stored in a large symbolic array divided into
 * chunks of size CLEANUP_STACK_CHUNK_SIZE per thread to avoid overlap between
 * threads.
 *
 * @param function Pointer to the cleanup function to be called.
 * @param arg      Argument to pass to the cleanup function.
 */
void pthread_cleanup_push(void (*function)(void *), void *arg)
{
  // Enable calling pthread_cleanup_pop from pthread_exit
  pthread_cleanup_enabled = 1;

  // Get the current thread ID
  pthread_t tid = __ESBMC_get_thread_id();

  // Get the current cleanup stack level for this thread
  size_t cleanup_level = __esbmc_get_cleanup_level();

  // Calculate the index for the cleanup entry in the symbolic infinite array.
  // Each thread gets a separate chunk of CLEANUP_STACK_CHUNK_SIZE slots to
  // avoid interference. Within the chunk, cleanup_level indexes the next free
  // slot.
  size_t index = tid * CLEANUP_STACK_CHUNK_SIZE + cleanup_level;

  // Store the cleanup function pointer and its argument at the calculated index
  __esbmc_cleanup_stack[index].function = (void *)function;
  __esbmc_cleanup_stack[index].arg = arg;

  // Increase the cleanup stack level for the thread
  __esbmc_set_cleanup_level(cleanup_level + 1);
}

/**
 * Pop a cleanup handler from the current thread's cleanup stack and optionally
 * execute it.
 *
 * This function removes the most recently pushed cleanup handler.
 * If execute is non-zero, it calls the cleanup function with the stored
 * argument.
 *
 * @param execute If non-zero, execute the popped cleanup handler.
 */
void pthread_cleanup_pop(int execute)
{
  // This checks for API contract violation (undefined behavior)
  __ESBMC_assert(pthread_cleanup_enabled, "API contract: push/pop must match");

  // Get the current thread ID
  pthread_t tid = __ESBMC_get_thread_id();

  // Get the current cleanup stack level
  size_t cleanup_level = __esbmc_get_cleanup_level();

  // Assume the cleanup level is positive (there is a cleanup handler to pop)
  __ESBMC_assume(cleanup_level > 0);

  // Decrement the cleanup level to point to the handler being popped
  cleanup_level--;

  // Update the cleanup level
  __esbmc_set_cleanup_level(cleanup_level);

  if (execute)
  {
    // Calculate the index in the infinite symbolic cleanup stack for this
    // thread and level
    size_t index = tid * CLEANUP_STACK_CHUNK_SIZE + cleanup_level;

    // Retrieve the stored cleanup function and argument
    void (*function)(void *) =
      (void (*)(void *))__esbmc_cleanup_stack[index].function;
    void *arg = __esbmc_cleanup_stack[index].arg;

    // Assume the function pointer is not NULL before calling
    __ESBMC_assume(function != NULL);

    // Call the cleanup function with the provided argument
    function(arg);
  }
}

/* Python ``threading.Thread`` helpers.
 *
 * The Python frontend's AST rewrite of ``threading.Thread`` lowers
 * each construction site to a per-site ``void(void)`` trampoline (a
 * Python function reading its arguments from module-level globals)
 * plus calls to these three intrinsics:
 *
 *   1. The spawn itself uses ``__ESBMC_spawn_thread`` directly — its
 *      argument has to be a literal ``address_of`` of the trampoline
 *      symbol (see ``intrinsic_spawn_thread`` in
 *      ``builtin_functions/threads.cpp``), and the Python converter
 *      wraps the trampoline reference accordingly.
 *
 *   2. ``__pyt_init_tid(tid)`` sets the pthread bookkeeping for the
 *      freshly-spawned thread (running/ended flags, counter bumps) so
 *      ``__pyt_join`` and the deadlock detector see consistent state.
 *      Mirrors the bookkeeping ``pthread_create`` does after its own
 *      call to ``__ESBMC_spawn_thread``.
 *
 *   3. ``__pyt_terminate()`` marks the calling thread ended,
 *      decrements the running count, and cuts subsequent execution
 *      paths. The synthesised trampoline calls this as its last
 *      statement so ``__pyt_join`` can observe the ``ended`` flag.
 *
 *   4. ``__pyt_join(tid)`` blocks until the named thread is ended.
 *      Mirrors ``pthread_join_switch`` (deadlock-aware) so symex's
 *      interleaving search can find the right schedule.
 */

void __pyt_init_tid(unsigned int tid)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  __ESBMC_num_total_threads++;
  __ESBMC_num_threads_running++;
  __ESBMC_pthread_thread_running[tid] = 1;
  __ESBMC_pthread_thread_ended[tid] = 0;
  __ESBMC_pthread_end_values[tid] = NULL;
  __ESBMC_atomic_end();
}

void __pyt_terminate(void)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  pthread_t threadid = __ESBMC_get_thread_id();
  __ESBMC_pthread_thread_ended[threadid] = 1;
  __ESBMC_num_threads_running--;
  __ESBMC_release_blocked_threads(__ESBMC_pthread_join_waiters[threadid]);
  __ESBMC_pthread_join_waiters[threadid] = 0;
  // ``pthread_trampoline`` additionally assumes
  // ``__ESBMC_blocked_threads_count == 0`` to prune deadlocked
  // schedules from its own path; we deliberately omit that assume
  // here so the join-side deadlock detector
  // (``blocked_threads_count != num_threads_running`` in
  // ``__pyt_join``) is the sole oracle, avoiding a circular
  // dependency where the joiner's pending block forces the spawned
  // thread to stall in terminate.
  __ESBMC_terminate_thread();
  __ESBMC_atomic_end(); // unreachable; mirrors pthread_trampoline.
  __ESBMC_assume(0);
}

void __pyt_join(unsigned int thread)
{
__ESBMC_HIDE:;
  __ESBMC_atomic_begin();
  _Bool ended = __ESBMC_pthread_thread_ended[(int)thread];
  if (!ended)
  {
    // Register as a waiter so __pyt_terminate can cancel this bump; without
    // it the counter saturates and every later block looks like a deadlock.
    __ESBMC_pthread_join_waiters[(int)thread]++;
    __ESBMC_blocked_threads_count++;
    // Deadlock if every running thread is now blocked.
    __ESBMC_assert(
      __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
      "Deadlocked state in __pyt_join");
  }
  __ESBMC_atomic_end();
  // Block this thread until the target has ended.
  __ESBMC_assume(ended);
}

/* threading.Lock deadlock-aware bookkeeping.
 *
 * Called from ``Lock.acquire`` in the deadlock-aware variant of the
 * Python operational model (``models/threading_deadlock.py``) on the
 * branch where the lock is already held by another thread. Mirrors the
 * else-branch of ``pthread_mutex_lock_check``: bump the global blocked
 * counter and assert that not every running thread is now blocked. The
 * Python caller wraps this call in its own ``__ESBMC_atomic_begin`` /
 * ``__ESBMC_atomic_end`` pair, so the bump-and-assert is atomic with
 * the lock-field read that decided to block.
 *
 * The counter bump persists on a path that the caller then kills with
 * ``__ESBMC_assume(unlocked)``; symex's interleaving search observes
 * the bumped value on alternative schedules where two or more threads
 * have all reached this point, which is where the global deadlock
 * predicate (``blocked_threads_count == num_threads_running``) becomes
 * true.
 */
void __ESBMC_pylock_block_and_check(void)
{
__ESBMC_HIDE:;
  __ESBMC_blocked_threads_count++;
  __ESBMC_assert(
    __ESBMC_blocked_threads_count != __ESBMC_num_threads_running,
    "Deadlocked state in threading.Lock.acquire");
}

/* Drains a threading.Lock's waiter count, called from ``Lock.release`` in
 * ``models/threading_deadlock.py``. Mirrors what ``pthread_mutex_unlock_check``
 * does with ``__ESBMC_mutex_waiters``: without it the bumps made by
 * ``__ESBMC_pylock_block_and_check`` accumulate and a later, unrelated block
 * reads as a deadlock (#6489). Named ``__pyt_*`` rather than ``__ESBMC_*``
 * because symex intercepts the latter prefix in ``run_intrinsic`` and would
 * never run this body.
 */
void __pyt_lock_release_waiters(unsigned int waiters)
{
__ESBMC_HIDE:;
  __ESBMC_release_blocked_threads(waiters);
}
