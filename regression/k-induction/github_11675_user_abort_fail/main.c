/* check_var_name skips any identifier containing "pthread_lib", so the loop's
   havoc leaves this flag alone. */
int pthread_lib_flag = 0;
/* A returning abort() of the program's own (C11 7.1.3p1 without <stdlib.h>):
   the walk must follow it rather than end the path at it. */
static void abort(void) { pthread_lib_flag = 1; }
int main()
{
  unsigned i = 0;
  while (i < 20)
  {
    if (i == 0)
      abort();
    i++;
  }
  __ESBMC_assert(pthread_lib_flag == 0, "flag still clear");
  return 0;
}
