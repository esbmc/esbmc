/* #10990: the thread that sees done already set frees the heap object, but
   the other writes it after setting done. */
#include <pthread.h>
#include <stdlib.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int done;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int d = done;
  done = 1;
  pthread_mutex_unlock(&m);
  if (d)
    free(arg);
  else
    *(int *)arg = 1;
  return 0;
}
int main(void)
{
  pthread_t a, b;
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  pthread_create(&a, 0, t, p);
  pthread_create(&b, 0, t, p);
  return 0;
}
