#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int data;
void *worker(void *arg)
{
  int *r = malloc(sizeof(int));
  if (!r)
    pthread_exit(0);
  *r = data + 1;
  pthread_exit(r);
}
int main()
{
  data = 4;
  pthread_t t;
  int *r;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, (void **)&r);
  if (r)
  {
    assert(*r == 5);
    free(r);
  }
  return 0;
}
