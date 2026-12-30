#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <stdint.h>
#  include <sys/msg.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);
void __VERIFIER_nondet_memory(void *mem, size_t size);

/* Which queues exist and what they hold is not modelled. */
int msgget(key_t key, int flag)
{
__ESBMC_HIDE:;
  int id = nondet_int();
  if (id >= 0)
    return id;
  __ESBMC_fail_errno();
  return -1;
}

int msgsnd(int id, const void *message, size_t size, int flag)
{
__ESBMC_HIDE:;
  // The kernel refuses a type below 1.
  if (*(const long *)message >= 1 && nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
}

ssize_t msgrcv(int id, void *message, size_t size, long type, int flag)
{
__ESBMC_HIDE:;
  if (size > PTRDIFF_MAX || nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  size_t received = nondet_ulong();
  __ESBMC_assume(received <= size);
  long kind = nondet_long();
  __ESBMC_assume(kind >= 1);
  // MSG_EXCEPT, a flag of Linux, asks for any other type.
  const int except = 020000;
  __ESBMC_assume(type <= 0 || kind == type || (flag & except));
  // A negative type asks for one up to its absolute value.
  __ESBMC_assume(type >= 0 || -kind >= type);
  __VERIFIER_nondet_memory((char *)message + sizeof(long), received);
  *(long *)message = kind;
  return (ssize_t)received;
}

int msgctl(int id, int command, struct msqid_ds *status)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  if (command == IPC_STAT)
  {
    struct msqid_ds any;
    *status = any;
  }
  return 0;
}
#endif
