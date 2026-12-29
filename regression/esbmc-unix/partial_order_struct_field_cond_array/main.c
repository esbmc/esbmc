/* #10990: a global struct may hold an array of condition variables; a wait
   on an element at a symbolic index sees the data set before its signal. */
#include <pthread.h>
#include <assert.h>
struct queue
{
  pthread_mutex_t m;
  pthread_cond_t c[2];
  int full;
  int item;
} q;
int k;
int nondet_int();
void *producer(void *a)
{
  pthread_mutex_lock(&q.m);
  q.item = 7;
  q.full = 1;
  pthread_cond_signal(&q.c[k]);
  pthread_mutex_unlock(&q.m);
  return 0;
}
int main()
{
  pthread_t id;
  k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  pthread_mutex_init(&q.m, 0);
  pthread_cond_init(&q.c[k], 0);
  pthread_create(&id, 0, producer, 0);
  pthread_mutex_lock(&q.m);
  while (!q.full)
    pthread_cond_wait(&q.c[k], &q.m);
  assert(q.item == 7);
  pthread_mutex_unlock(&q.m);
  return 0;
}
