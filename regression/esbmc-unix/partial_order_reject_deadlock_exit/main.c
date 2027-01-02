/* #10990: __ESBMC_terminate_thread in user code ends main without recording
   an end, so the deadlock claim would take it for the process's end. */
#include <pthread.h>
void __ESBMC_terminate_thread(void);
void *t(void *arg)
{
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  __ESBMC_terminate_thread();
  return 0;
}
