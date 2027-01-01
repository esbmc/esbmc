/* esbmc/esbmc#14444: as github_14444_fail, but the writer has its own variable. */
#include <pthread.h>
int x = 1, y, z;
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
  z = 1;
  return 0;
}
int main(void)
{
  pthread_t t1, t2;
  pthread_create(&t1, 0, reader, 0);
  pthread_create(&t2, 0, writer, 0);
  return 0;
}
