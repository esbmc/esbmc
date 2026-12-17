/* #10990: a write through a pointer to an element of a global array races
   with a write to the same element. */
#include <pthread.h>
int a[2];
void *t(void *arg)
{
  int *p = &a[1];
  *p = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  a[1] = 1;
  return 0;
}
