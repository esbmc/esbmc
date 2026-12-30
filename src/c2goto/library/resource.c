#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/resource.h>
#  include <sys/types.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* The program's structs can differ from those of this file in the types of
 * their members, so no member is accessed by name. Both start with the two
 * times. */
struct __esbmc_rusage_times
{
  time_t user_sec;
  long user_usec;
  time_t system_sec;
  long system_usec;
};

int getrusage(int who, struct rusage *usage)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct rusage any;
  *usage = any;
  struct __esbmc_rusage_times times;
  __ESBMC_assume(times.user_sec >= 0 && times.system_sec >= 0);
  __ESBMC_assume(times.user_usec >= 0 && times.user_usec <= 999999);
  __ESBMC_assume(times.system_usec >= 0 && times.system_usec <= 999999);
  *(struct __esbmc_rusage_times *)usage = times;
  return 0;
}

int getrlimit(int resource, struct rlimit *limit)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct rlimit any;
  *limit = any;
  return 0;
}
#endif
