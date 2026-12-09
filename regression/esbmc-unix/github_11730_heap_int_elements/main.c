#include <pthread.h>
#include <stdlib.h>
int *datas;
void *thread(void *arg)
{
  int i = (int)(long)arg;
  datas[i] = 1;
  return 0;
}
int main()
{
  pthread_t t[2];
  int n = __VERIFIER_nondet_int();
  if (n < 2)
    return 0;
  datas = malloc(n * sizeof(int));
  for (int i = 0; i < 2; i++)
    pthread_create(&t[i], 0, thread, (void *)(long)i);
  for (int i = 0; i < 2; i++)
    pthread_join(t[i], 0);
  return 0;
}
