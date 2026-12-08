#include <pthread.h>

int x;
pthread_mutex_t m;

void *add(void *arg)
{
  pthread_mutex_lock(&m);
  x = x + 1;
  pthread_mutex_unlock(&m);
  return NULL;
}

void *set(void *arg)
{
  x = 2;
  return NULL;
}

int main(void)
{
  pthread_t id1, id2;
  pthread_create(&id1, NULL, add, NULL);
  pthread_create(&id2, NULL, set, NULL);
  pthread_join(id1, NULL);
  pthread_join(id2, NULL);
  return 0;
}
