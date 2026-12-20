#include <pthread.h>
#include <stdio.h>
void *t(void *a)
{
  puts("thread");
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  puts("main");
  return 0;
}
