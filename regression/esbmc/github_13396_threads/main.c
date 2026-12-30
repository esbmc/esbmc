#include <pthread.h>
#include <string.h>

void *report(void *arg)
{
  char *message = strerror(1000);
  char first = *message;
  return NULL;
}

int main(void)
{
  pthread_t a, b;
  pthread_create(&a, NULL, report, NULL);
  pthread_create(&b, NULL, report, NULL);
  pthread_join(a, NULL);
  pthread_join(b, NULL);
  return 0;
}
