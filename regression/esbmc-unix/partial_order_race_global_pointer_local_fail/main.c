/* #10990: a global pointer holds the address of a field of main's local,
 * which reaches the function that stores it through a parameter. The threads
 * read and write without the lock, so one update may be lost. */
#include <pthread.h>
#include <assert.h>
#include <stddef.h>
struct data
{
  pthread_mutex_t lock;
  int dev;
  int n;
};
int *shared_dev;
pthread_t t1, t2;
void *t(void *arg)
{
  struct data *d =
    (struct data *)((char *)shared_dev - offsetof(struct data, dev));
  int v = d->n;
  d->n = v + 1;
  return 0;
}
void probe(struct data *d)
{
  pthread_mutex_init(&d->lock, 0);
  d->n = 0;
  shared_dev = &d->dev;
  pthread_create(&t1, 0, t, 0);
  pthread_create(&t2, 0, t, 0);
}
int main()
{
  struct data d;
  probe(&d);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(d.n == 2);
  return 0;
}
