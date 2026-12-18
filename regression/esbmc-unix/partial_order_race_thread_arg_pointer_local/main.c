/* #10990: the threads lock around their accesses to main's local, which
 * they reach through a pointer copied into a local of the spawner. */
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
  pthread_mutex_lock(&d->lock);
  d->n = d->n + 1;
  pthread_mutex_unlock(&d->lock);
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
