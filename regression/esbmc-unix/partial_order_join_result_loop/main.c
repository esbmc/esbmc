#include <pthread.h>
#include <assert.h>
void *worker(void *arg)
{
  long id = (long)arg;
  if (id == 1)
    pthread_exit((void *)10);
  return (void *)(id * 100);
}
void *res;
int main()
{
  pthread_t t[3];
  long sum = 0;
  for (long i = 0; i < 3; i++)
    pthread_create(&t[i], 0, worker, (void *)i);
  for (int i = 0; i < 3; i++)
  {
    void *r;
    pthread_join(t[i], &r);
    sum += (long)r;
  }
  pthread_join(t[0], &res);
  assert(sum == 210 && res == 0);
  return 0;
}
