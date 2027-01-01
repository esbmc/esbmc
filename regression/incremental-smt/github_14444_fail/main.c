/* esbmc/esbmc#14444: the bound cuts rec, so the schedules in which it reads x
   again are not explored, and a thread must not be put to sleep on them. */
#include <pthread.h>
int x = 1, y;
void rec(void)
{
  if (x == 1)
  {
    y++;
    rec();
  }
}
void *reader(void *arg)
{
  rec();
  return 0;
}
void *writer(void *arg)
{
  x = 0;
  return 0;
}
int main(void)
{
  pthread_t t1, t2;
  pthread_create(&t1, 0, reader, 0);
  pthread_create(&t2, 0, writer, 0);
  return 0;
}
