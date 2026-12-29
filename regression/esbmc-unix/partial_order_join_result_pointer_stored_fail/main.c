#include <assert.h>
#include <pthread.h>
int a = 5, b;
void *p = &b;
void *worker(void *arg) { return &a; }
void *reader(void *arg) { assert(*(int *)p == 6); return 0; }
int main()
{
  pthread_t t, u;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, &p);
  pthread_create(&u, 0, reader, 0);
  pthread_join(u, 0);
  return 0;
}
