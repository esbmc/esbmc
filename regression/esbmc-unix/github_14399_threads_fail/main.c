#include <pthread.h>
#include <stdlib.h>

void *leak(void *arg)
{
  char *p = malloc(1);
  return NULL;
}

int main(void)
{
  pthread_t first, second;
  pthread_create(&first, NULL, leak, NULL);
  pthread_join(first, NULL);
  pthread_create(&second, NULL, leak, NULL);
  pthread_join(second, NULL);
  return 0;
}
