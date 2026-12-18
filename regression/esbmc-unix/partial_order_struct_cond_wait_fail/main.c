/* #10990: the producer sets the flag before the item, so a consumer woken by
   the flag can read the item before it is written. */
#include <pthread.h>
#include <assert.h>
struct queue
{
  pthread_mutex_t m;
  pthread_cond_t c;
  int full;
  int item;
} q;
void *producer(void *a)
{
  pthread_mutex_lock(&q.m);
  q.full = 1;
  pthread_cond_signal(&q.c);
  pthread_mutex_unlock(&q.m);
  q.item = 7;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_mutex_init(&q.m, 0);
  pthread_cond_init(&q.c, 0);
  pthread_create(&id, 0, producer, 0);
  pthread_mutex_lock(&q.m);
  while (!q.full)
    pthread_cond_wait(&q.c, &q.m);
  assert(q.item == 7);
  pthread_mutex_unlock(&q.m);
  return 0;
}
