/* #10990: as partial_order_race_thread_arg_pointer_local, but the threads
 * do not lock, so their accesses to main's local race. */
#include <pthread.h>
#include <assert.h>
struct data
{
  pthread_mutex_t lock;
  int n;
};
pthread_t t1, t2;
void *t(void *arg)
{
  struct data *d = arg;
  int v = d->n;
  d->n = v + 1;
  return 0;
}
void start(struct data *d)
{
  struct data *p = d;
  void *arg = &p->lock;
  pthread_create(&t1, 0, t, arg);
  pthread_create(&t2, 0, t, arg);
}
int main()
{
  struct data d;
  pthread_mutex_init(&d.lock, 0);
  d.n = 0;
  start(&d);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(d.n == 2);
  return 0;
}
