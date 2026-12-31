/* #13861: concurrent calls of malloc through a pointer return distinct blocks. */
#include <pthread.h>
#include <stdlib.h>

void *run(void *arg)
{
  void *(*alloc)(size_t) = malloc;
  void *p = alloc(4);
  free(p);
  return 0;
}

int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, run, 0);
  pthread_create(&b, 0, run, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
