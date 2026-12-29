/* #10990: whichever of two threads takes the lock last frees the heap
   object; the other only writes it before. */
#include <pthread.h>
#include <stdlib.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int done;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  if (done)
    free(arg);
  else
  {
    *(int *)arg = 1;
    done = 1;
  }
  pthread_mutex_unlock(&m);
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
