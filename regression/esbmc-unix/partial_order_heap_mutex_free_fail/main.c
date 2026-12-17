/* #10990: main frees the heap mutex while threads may still lock it. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
pthread_mutex_t *m;
int x;
void *t(void *a)
{
  pthread_mutex_lock(m);
  x = x + 1;
  pthread_mutex_unlock(m);
  return 0;
}
int main()
{
  m = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
  if (!m)
    return 0;
  pthread_mutex_init(m, 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  free(m);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
