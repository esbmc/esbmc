/* #11730: under --32, a thread id read from a malloc'd array mixed a 64-bit
 * offset into a 32-bit add and Z3 rejected the formula. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
pthread_t *tids;
int data;
void *worker(void *arg)
{
  data = 1;
  return 0;
}
void *joiner(void *arg)
{
  pthread_t worker_id = tids[1];
  (void)worker_id;
  return 0;
}
int main()
{
  tids = malloc(2 * sizeof(pthread_t));
  if (!tids)
    abort();
  pthread_create(&tids[1], 0, worker, 0);
  pthread_create(&tids[0], 0, joiner, 0);
  pthread_join(tids[0], 0);
  assert(data == 1);
  return 0;
}
