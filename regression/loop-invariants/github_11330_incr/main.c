#include <pthread.h>

int a_data, b_data;

void *task(void *arg)
{
  int idx;
  __ESBMC_loop_invariant(a_data == b_data);
  __ESBMC_loop_invariant(0 <= idx && idx <= 10);
  for (idx = 0; idx < 10; ++idx)
  {
    ++a_data;
    ++b_data;
  }
  __ESBMC_assert(a_data == b_data, "post 0");
  return NULL;
}

int main()
{
  a_data = 0;
  b_data = 0;
  int idx;
  __ESBMC_loop_invariant(a_data == b_data);
  __ESBMC_loop_invariant(0 <= idx && idx <= 10);
  for (idx = 0; idx < 10; ++idx)
  {
    ++a_data;
    ++b_data;
  }
  __ESBMC_assert(a_data == b_data, "post 1");
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  pthread_join(th, NULL);
  __ESBMC_assert(a_data == b_data, "end");
}
