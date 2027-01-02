/* #13721: stdio locks its streams, so sharing one is not a data race. */
#include <pthread.h>
#include <stdio.h>

void *flush(void *arg)
{
  fflush(stdout);
  return NULL;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, NULL, flush, NULL);
  ferror(stdout);
  pthread_join(thread, NULL);
}
