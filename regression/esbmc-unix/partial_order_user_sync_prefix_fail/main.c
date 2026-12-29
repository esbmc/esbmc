#include <assert.h>
#include <pthread.h>

pthread_mutex_t m;
pthread_cond_t cv;
int permits = 1;
int x;

void sem_wait_permit(void)
{
  pthread_mutex_lock(&m);
  while (permits == 0)
    pthread_cond_wait(&cv, &m);
  permits = permits - 1;
  pthread_mutex_unlock(&m);
}

void sem_post_permit(void)
{
  pthread_mutex_lock(&m);
  permits = permits + 1;
  pthread_cond_signal(&cv);
  pthread_mutex_unlock(&m);
}

void *worker(void *arg)
{
  if (arg)
    sem_wait_permit();
  int tmp = x;
  x = tmp + 1;
  if (arg)
    sem_post_permit();
  return 0;
}

int main()
{
  pthread_t a, b;
  pthread_mutex_init(&m, 0);
  pthread_cond_init(&cv, 0);
  pthread_create(&a, 0, worker, 0);
  pthread_create(&b, 0, worker, (void *)1);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
