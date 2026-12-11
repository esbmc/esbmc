#include <pthread.h>
#include <stdlib.h>

int *data;
int next;
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

void *thr(void *arg)
{
  pthread_mutex_lock(&lock);
  int c = next;
  next = next + 1;
  pthread_mutex_unlock(&lock);
  data[c] = 1;
  return 0;
}

int main()
{
  pthread_t t[2];
  data = malloc(2 * sizeof(int));
  if (data == 0)
    return 0;
  for (int i = 0; i < 2; i++)
    pthread_create(&t[i], 0, thr, 0);
  return 0;
}
