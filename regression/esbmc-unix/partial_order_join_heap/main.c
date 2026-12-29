/* #10990: a join reads a thread id stored in heap memory. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
int x;
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  x = x + 1;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  int i;
  pthread_t *ids = malloc(2 * sizeof(pthread_t));
  if (!ids)
    return 0;
  for (i = 0; i < 2; i++)
    pthread_create(&ids[i], 0, t, 0);
  for (i = 0; i < 2; i++)
    pthread_join(ids[i], 0);
  assert(x == 2);
  free(ids);
  return 0;
}
